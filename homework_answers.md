# SGLang Paper - Homework Answers

## 1. How does RadixAttention work?

### Core Idea

In standard LLM serving, once a request finishes, its KV cache (the intermediate key-value tensors computed during attention) gets thrown away. This is wasteful because many requests share common prefixes — the same system prompt, the same few-shot examples, the same conversation history up to a certain point. RadixAttention keeps these KV cache tensors around and organizes them in a radix tree so future requests can skip recomputing them.

### The Radix Tree Structure

A radix tree (also called a Patricia trie) is a compressed prefix tree where edges can hold sequences of tokens, not just single tokens. In SGLang's case:

- **Keys** = sequences of tokens (from prompts and generated outputs)
- **Values** = the corresponding KV cache tensors stored on the GPU

Each node in the tree represents the KV cache for a consecutive span of tokens. A path from root to leaf represents a full prompt. When two prompts share the same prefix, they share the same nodes up to the point where they diverge — so the KV cache for the shared part is stored only once.

### How Prefix Matching Works

When a new request comes in, the runtime walks the radix tree from the root, matching the new request's tokens against existing edges. It finds the longest prefix that already has cached KV tensors. Only the remaining suffix needs to go through the prefill computation. The frontend always sends full prompts; the runtime handles the matching automatically.

### Eviction Policy

GPU memory is finite, so you can't cache everything forever. RadixAttention uses an LRU (Least Recently Used) eviction policy. When memory runs out, it recursively evicts leaf nodes that haven't been accessed recently. Since it's a tree, you can only evict leaves — internal nodes that are prefixes of other cached sequences stay until their children are evicted first.

### Cache-Aware Scheduling

To maximize cache hits, SGLang schedules batches of requests in a specific order. It sorts requests by longest-shared-prefix-first, which is equivalent to a depth-first traversal of the radix tree. This way, requests that share prefixes get processed together, and the shared KV cache stays warm in memory instead of getting evicted between unrelated requests.

### Example: Multi-Turn Customer Support Chatbot

Suppose we have a customer support bot that uses the same system prompt for all conversations:

```
System: You are a helpful customer support agent for TechCorp.
Be polite, concise, and reference our return policy when relevant.
```

**Turn 1 — User A asks:** "How do I return a laptop?"

The full prompt (system + user message) gets processed. The KV cache for the entire sequence is stored in the radix tree. The tree now has one path:

```
[root] --> ["System: You are a helpful... relevant."] --> ["User: How do I return a laptop?"] --> ["Assistant: To return your laptop..."]
```

**Turn 2 — User B asks:** "Can I get a refund on headphones?"

User B's prompt starts with the same system message. The runtime walks the tree, finds that the system prompt prefix already has cached KV tensors, and reuses them. It only needs to compute the KV cache for "User: Can I get a refund on headphones?" — saving the entire prefill cost for the system prompt. The tree now forks:

```
[root] --> ["System: You are a helpful... relevant."]
                ├── ["User: How do I return a laptop?"] --> ["Assistant: To return your laptop..."]
                └── ["User: Can I get a refund on headphones?"] --> ["Assistant: For a refund..."]
```

**Turn 3 — User A sends a follow-up:** "What if I lost the receipt?"

Now User A's conversation continues. The runtime matches not just the system prompt but also User A's first turn and the assistant's reply — all of that is already cached. It only computes KV cache for the new message "User: What if I lost the receipt?" This is a much deeper reuse than just sharing the system prompt.

This is where RadixAttention really shines compared to simpler prefix caching: it handles multi-level sharing (system prompt shared across all users, conversation history shared within the same user's session) automatically through the tree structure, without any manual annotation.


## 2. Benchmarks and Workloads

The paper evaluates SGLang on a diverse set of benchmarks from the `benchmark/` directory. They can be grouped by the kind of workload pattern they stress:

### (a) Few-Shot Learning Benchmarks — MMLU, HellaSwag

These benchmarks test knowledge and reasoning by prepending the same few-shot examples to every question. **MMLU** uses 5-shot examples for each subject, and every question in that subject shares the same prefix. RadixAttention caches the few-shot prefix once and reuses it across all questions, cutting down prefill computation and memory usage.

**HellaSwag** goes further — it has two levels of sharing. The few-shot examples are shared across all questions (like MMLU), but additionally each question has multiple answer choices that share the question text as a common prefix. So the KV cache gets reused at both the few-shot level and the per-question level. These benchmarks demonstrate how prefix sharing directly translates to throughput gains.

### (b) Agent Workloads — ReAct, Generative Agents

**ReAct** implements the Reasoning+Acting paradigm where an LLM iteratively thinks, takes actions (e.g., web search), and observes results. Each iteration appends to the growing conversation, so the KV cache from previous iterations is reused. The benchmark uses HotpotQA for evaluation.

**Generative Agents** simulates autonomous agents in a game-like environment where agents repeatedly call the LLM with a growing context of observations and memories. Both benchmarks stress the ability to reuse increasingly long prefixes across sequential LLM calls within a single program execution.

### (c) Complex Reasoning — Tree-of-Thought, Multi-Chain Reasoning

**Tree-of-Thought** explores multiple reasoning paths from a shared problem statement, branching into different candidate solutions and evaluating them. This creates a tree-shaped pattern of LLM calls where many branches share a common prefix up to the branching point. SGLang exploits this with both KV cache reuse at branch points and parallel execution of independent branches.

**Multi-Chain Reasoning** runs multiple independent chains-of-thought from the same prompt and aggregates results — similar sharing pattern but with a flatter fan-out. Both benchmarks highlight SGLang's ability to parallelize generation calls within a single program and reuse shared prefixes.

### (d) Constrained/Structured Output — JSON Decoding, JSON Schema

These benchmarks (**json_decode_regex**, **json_jump_forward**, **long_json_decode**, **json_schema**) test SGLang's compressed finite state machine (FSM) optimization for structured output. When the model is forced to output valid JSON matching a schema or regex, SGLang's compressed FSM can "jump forward" over deterministic tokens (like fixed keys in a JSON schema), avoiding token-by-token decoding for parts of the output that are already determined by the constraint. The paper reports roughly 3x faster JSON decoding compared to baselines.

### (e) Multi-Modal Benchmarks — LLaVA Bench, MMMU

**LLaVA Bench** (llava-bench-in-the-wild) evaluates image understanding on LLaVA-v1.5-7B, and video understanding was tested on LLaVA-NeXT-34B with ActivityNet. These benchmarks show that SGLang's optimizations generalize to multi-modal models, achieving up to 6x higher throughput on vision-language tasks.

### (f) Multi-Turn Chat

**Multi-Turn Chat** benchmarks simulate real-world conversational workloads where users have back-and-forth conversations. Each new turn reuses the KV cache of the entire prior conversation. This directly maps to how production chat services work and is one of the most practical applications of RadixAttention.

### (g) Other Benchmarks in the Repo

The `benchmark/` directory also includes **LLM Judge** (using an LLM to evaluate other LLM outputs), **Multi-Document QA** (answering questions across multiple documents with shared context), **Tip Suggestion**, and **Line Retrieval** (retrieving information from long documents). These represent additional real-world usage patterns like retrieval-augmented generation and long-context tasks.

### Overall Results

Across all these workloads, SGLang achieves up to **6.4x higher throughput** and up to **3.7x lower latency** compared to baselines (Guidance, vLLM v0.2.5, LMQL). The gains come from three sources: KV cache reuse via RadixAttention, exploiting intra-program parallelism, and faster constrained decoding with compressed FSMs. The paper also confirms these speedups hold on larger models (Mixtral-8x7B, Llama-70B) with tensor parallelism.
