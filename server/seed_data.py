SEED_DOCUMENTS = [
    {
        "text": (
            "Large Language Models (LLMs) are neural networks trained on massive text corpora to predict "
            "the next token in a sequence. Models like GPT-4, Claude, Gemini, and Llama are built on the "
            "transformer architecture and are trained on trillions of tokens scraped from the internet, books, "
            "and code repositories. The training process has two major phases: pre-training, where the model "
            "learns general language patterns through next-token prediction on raw text, and post-training, "
            "which includes supervised fine-tuning (SFT) on curated instruction-response pairs and "
            "reinforcement learning from human feedback (RLHF) to align the model with human preferences. "
            "Scaling laws discovered by Kaplan et al. at OpenAI show that model performance improves "
            "predictably as a power law of model size, dataset size, and compute budget, which drove the "
            "race to train ever-larger models. Modern LLMs demonstrate emergent capabilities — abilities "
            "like chain-of-thought reasoning, code generation, and few-shot learning that appear suddenly "
            "at certain scale thresholds rather than improving gradually. The cost of training frontier "
            "models has reached hundreds of millions of dollars, making it accessible only to a handful "
            "of organizations."
        ),
        "metadata": {
            "topic": "large_language_models",
            "category": "AI",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Dr. Andrej Karpathy",
        },
    },
    {
        "text": (
            "The context window of an LLM defines how many tokens it can process in a single forward pass. "
            "Early GPT models had a 2,048 token limit, while modern models like GPT-4 Turbo support 128K "
            "tokens and Gemini 1.5 Pro handles up to 1 million tokens. Extending context length is "
            "technically challenging because the self-attention mechanism has O(n²) computational complexity "
            "with respect to sequence length. Techniques like Rotary Position Embeddings (RoPE), ALiBi "
            "(Attention with Linear Biases), and Ring Attention enable longer contexts. Sparse attention "
            "patterns, sliding window attention (used in Mistral), and flash attention (an IO-aware exact "
            "attention algorithm) reduce the memory and compute requirements. Despite these advances, LLMs "
            "struggle with 'lost in the middle' problems — they attend well to information at the beginning "
            "and end of the context but may miss crucial details in the middle of long documents. "
            "Retrieval-Augmented Generation (RAG) offers an alternative approach: instead of cramming "
            "everything into the context window, retrieve only the most relevant chunks from a vector "
            "database and inject them into a shorter prompt."
        ),
        "metadata": {
            "topic": "context_windows",
            "category": "AI",
            "difficulty": "advanced",
            "year": 2025,
            "author": "Dr. Tri Dao",
        },
    },
    {
        "text": (
            "Prompt engineering is the practice of crafting effective instructions to elicit desired behavior "
            "from LLMs. Key techniques include zero-shot prompting (asking directly without examples), "
            "few-shot prompting (providing example input-output pairs), chain-of-thought prompting "
            "(instructing the model to 'think step by step'), and tree-of-thoughts (exploring multiple "
            "reasoning paths). System prompts set the model's persona and behavioral constraints, while "
            "user prompts contain the actual task. ReAct (Reasoning + Acting) prompting combines reasoning "
            "traces with tool-use actions, enabling models to interact with external systems. Structured "
            "output prompting uses JSON schemas or XML tags to constrain the model's output format. "
            "The effectiveness of prompts can vary dramatically across models — a prompt optimized for "
            "GPT-4 may underperform on Claude or Gemini. Meta-prompting, where an LLM writes prompts for "
            "another LLM, has shown surprisingly strong results. Despite its importance, prompt engineering "
            "remains more art than science, with no universal theory explaining why certain phrasings work "
            "better than others."
        ),
        "metadata": {
            "topic": "prompt_engineering",
            "category": "AI",
            "difficulty": "beginner",
            "year": 2025,
            "author": "Dr. Lilian Weng",
        },
    },
    {
        "text": (
            "Vibecoding is a software development paradigm where the programmer describes what they want "
            "in natural language and an AI coding assistant generates the implementation. Coined by Andrej "
            "Karpathy in early 2025, the term captures the shift from manually writing every line of code "
            "to 'vibing' with an AI — iterating through natural language descriptions, reviewing generated "
            "code, and refining through conversation. Tools like Cursor, GitHub Copilot, Windsurf, and "
            "Claude Code enable this workflow by combining LLMs with IDE integration, codebase context, "
            "and execution capabilities. Vibecoding dramatically accelerates prototyping and allows "
            "non-engineers to build working software, but critics argue it can produce fragile code that "
            "the developer doesn't fully understand. The approach works best for well-defined tasks with "
            "clear specifications and existing patterns, but struggles with novel architectures, complex "
            "system design, and performance-critical code. Professional developers increasingly use "
            "vibecoding for boilerplate, tests, and routine tasks while maintaining manual control over "
            "core architectural decisions."
        ),
        "metadata": {
            "topic": "vibecoding",
            "category": "software_engineering",
            "difficulty": "beginner",
            "year": 2025,
            "author": "Andrej Karpathy",
        },
    },
    {
        "text": (
            "AI coding assistants have evolved from simple autocomplete tools to powerful agentic systems "
            "that can understand entire codebases, execute commands, and iterate on solutions. GitHub "
            "Copilot, launched in 2021, was the first mainstream AI coding tool, powered by OpenAI's Codex "
            "model. Cursor took the concept further by integrating deep codebase understanding with "
            "multi-file editing capabilities. Claude Code and Gemini Code Assist represent the agentic "
            "generation — they can search codebases, run tests, fix errors, and deploy changes "
            "autonomously. Devin, introduced as the 'first AI software engineer', demonstrated long-running "
            "autonomous task completion. The key architectural pattern behind these tools combines an LLM "
            "with a retrieval system (for codebase context), a tool-use framework (for running commands), "
            "and an agent loop (for iterative problem-solving). Benchmarks like SWE-bench measure AI "
            "coding agents on real GitHub issues, with top systems now resolving over 50% of issues "
            "autonomously. The emergence of these tools is fundamentally reshaping how software is built."
        ),
        "metadata": {
            "topic": "ai_coding_assistants",
            "category": "software_engineering",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Scott Wu",
        },
    },
    {
        "text": (
            "The Transformer architecture, introduced in the 2017 paper 'Attention Is All You Need' by "
            "Vaswani et al. at Google, fundamentally changed deep learning by replacing recurrent neural "
            "networks with a pure attention-based mechanism. The core innovation is self-attention, which "
            "computes relationships between all pairs of tokens in a sequence simultaneously, enabling "
            "massive parallelization during training. The multi-head attention mechanism splits the "
            "attention computation into multiple 'heads' that attend to different representation subspaces "
            "— one head might capture syntactic dependencies while another captures semantic relationships. "
            "The architecture consists of an encoder (which processes input) and a decoder (which generates "
            "output), though many modern models use only one: BERT uses the encoder, GPT uses the decoder, "
            "and T5 uses both. Positional encodings inject sequence order information since attention is "
            "inherently permutation-invariant. Layer normalization and residual connections enable training "
            "very deep networks. The transformer's ability to scale with data and compute, combined with "
            "its parallelizability on GPUs, made it the foundation for the LLM revolution."
        ),
        "metadata": {
            "topic": "transformer_architecture",
            "category": "deep_learning",
            "difficulty": "advanced",
            "year": 2024,
            "author": "Dr. Ashish Vaswani",
        },
    },
    {
        "text": (
            "The attention mechanism computes a weighted sum of value vectors, where weights are determined "
            "by the compatibility between query and key vectors. Mathematically, Attention(Q, K, V) = "
            "softmax(QK^T / sqrt(d_k)) × V, where Q (queries), K (keys), and V (values) are linear "
            "projections of the input, and d_k is the key dimension used for scaling. The softmax "
            "operation creates a probability distribution over all positions, allowing each token to "
            "'attend to' the most relevant tokens in the sequence. Cross-attention, used in encoder-decoder "
            "models, allows the decoder to attend to encoder outputs. Grouped-query attention (GQA), used "
            "in Llama 2 and Mistral, shares key-value heads across multiple query heads to reduce memory "
            "during inference without significant quality loss. Multi-query attention (MQA) takes this "
            "further with a single shared KV head. Flash Attention by Tri Dao rewrites the attention "
            "computation to be IO-aware, reducing memory reads/writes to GPU HBM by tiling the computation "
            "and never materializing the full attention matrix, achieving 2-4x wall-clock speedups."
        ),
        "metadata": {
            "topic": "attention_mechanism",
            "category": "deep_learning",
            "difficulty": "advanced",
            "year": 2024,
            "author": "Dr. Tri Dao",
        },
    },
    {
        "text": (
            "Backpropagation is the foundational algorithm for training neural networks. It computes gradients "
            "of the loss function with respect to every weight in the network by applying the chain rule of "
            "calculus in reverse through the computational graph. The forward pass computes the network's "
            "output and loss, then the backward pass propagates error gradients from the output layer back "
            "through each layer. Optimizers like SGD, Adam (which combines momentum with adaptive learning "
            "rates), and AdamW (Adam with decoupled weight decay) use these gradients to update weights. "
            "Modern training involves mixed-precision training (using float16 or bfloat16 for faster "
            "computation with float32 master weights for stability), gradient accumulation (simulating larger "
            "batch sizes on limited GPU memory), and gradient checkpointing (trading compute for memory by "
            "recomputing activations during the backward pass). Learning rate scheduling with warmup and "
            "cosine decay is standard practice. Training large models requires distributed strategies: data "
            "parallelism (same model on multiple GPUs with different data), tensor parallelism (splitting "
            "layers across GPUs), and pipeline parallelism (splitting layers sequentially across GPUs)."
        ),
        "metadata": {
            "topic": "backpropagation_training",
            "category": "deep_learning",
            "difficulty": "intermediate",
            "year": 2024,
            "author": "Dr. Andrej Karpathy",
        },
    },
    {
        "text": (
            "Retrieval-Augmented Generation (RAG) is an architecture pattern that grounds LLM responses in "
            "external knowledge by retrieving relevant documents before generation. The pipeline works in "
            "three stages: first, documents are chunked into passages and converted into vector embeddings "
            "using models like OpenAI's text-embedding-3 or open-source alternatives like BGE and E5. "
            "These embeddings are stored in a vector database (Pinecone, Weaviate, Qdrant, Chroma). At "
            "query time, the user's question is embedded using the same model, similar chunks are retrieved "
            "via approximate nearest neighbor search, and these chunks are injected into the LLM's context "
            "window alongside the question. RAG dramatically reduces hallucinations by giving the model "
            "factual source material to reference. Advanced RAG techniques include hybrid search (combining "
            "vector similarity with keyword BM25 scoring), re-ranking retrieved chunks with cross-encoder "
            "models, query expansion (generating multiple search queries from the original question), and "
            "agentic RAG where the LLM decides when and what to retrieve rather than always retrieving."
        ),
        "metadata": {
            "topic": "retrieval_augmented_generation",
            "category": "AI",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Dr. Patrick Lewis",
        },
    },
    {
        "text": (
            "Vector databases are specialized systems designed to store, index, and query high-dimensional "
            "vector embeddings at scale. They have become critical infrastructure for AI applications "
            "including semantic search, recommendation systems, and RAG pipelines. Unlike traditional "
            "databases that match exact values, vector databases find the most similar items using distance "
            "metrics like cosine similarity, euclidean distance, or dot product. The core challenge is "
            "approximate nearest neighbor (ANN) search — finding the k closest vectors in sub-linear time. "
            "Key algorithms include HNSW (Hierarchical Navigable Small World), which builds a multi-layer "
            "graph enabling O(log N) search; IVF (Inverted File Index), which partitions vectors into "
            "clusters using k-means; and product quantization, which compresses vectors for memory efficiency. "
            "Production systems like Pinecone, Weaviate, Milvus, Qdrant, and Chroma handle billions of "
            "vectors with millisecond latency. The choice of embedding model is critical — models like "
            "OpenAI ada-002, Cohere embed-v3, and open-source BAAI/bge-large produce vectors of varying "
            "dimensions and quality for different use cases."
        ),
        "metadata": {
            "topic": "vector_databases",
            "category": "AI",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Dr. Alex Rivera",
        },
    },
    {
        "text": (
            "Text embeddings are dense vector representations that capture the semantic meaning of text in "
            "a high-dimensional space. Similar texts are mapped to nearby points, enabling semantic search "
            "that goes beyond keyword matching. Modern embedding models are trained using contrastive "
            "learning — the model learns to pull semantically similar pairs closer together while pushing "
            "dissimilar pairs apart in the embedding space. The training process uses hard negative mining "
            "to find challenging examples that are textually similar but semantically different. Key models "
            "include OpenAI's text-embedding-3-small (1536 dimensions), Cohere's embed-v3, Google's Gecko, "
            "and open-source models like BGE, E5, and GTE from the MTEB (Massive Text Embedding Benchmark) "
            "leaderboard. Matryoshka Representation Learning (MRL) trains embeddings that can be truncated "
            "to smaller dimensions with minimal quality loss, enabling flexible storage-quality tradeoffs. "
            "The choice of embedding model significantly impacts retrieval quality — domain-specific "
            "fine-tuning on your actual data often outperforms larger general-purpose models."
        ),
        "metadata": {
            "topic": "text_embeddings",
            "category": "AI",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Dr. Nils Reimers",
        },
    },
    {
        "text": (
            "Fine-tuning adapts a pre-trained LLM to a specific task or domain by continuing training on a "
            "curated dataset. Full fine-tuning updates all model parameters but requires significant GPU "
            "memory and compute. Parameter-Efficient Fine-Tuning (PEFT) methods dramatically reduce costs: "
            "LoRA (Low-Rank Adaptation) freezes the original weights and trains small rank-decomposition "
            "matrices that modify the model's behavior, typically adding less than 1% new parameters. "
            "QLoRA combines LoRA with 4-bit quantization, enabling fine-tuning of 65B parameter models on a "
            "single 48GB GPU. Adapter layers insert small trainable modules between frozen transformer "
            "layers. Prefix tuning prepends trainable virtual tokens to the input. The quality of "
            "fine-tuning data is far more important than quantity — a few thousand high-quality examples "
            "often outperform millions of noisy ones. Instruction tuning teaches the model to follow "
            "diverse instructions, while domain-specific fine-tuning improves performance on specialized "
            "tasks like medical diagnosis, legal analysis, or code generation. Tools like Hugging Face's "
            "TRL, Axolotl, and LLaMA-Factory streamline the fine-tuning workflow."
        ),
        "metadata": {
            "topic": "fine_tuning",
            "category": "AI",
            "difficulty": "advanced",
            "year": 2025,
            "author": "Dr. Edward Hu",
        },
    },
    {
        "text": (
            "AI alignment ensures that AI systems behave in accordance with human values and intentions. "
            "For LLMs, the primary alignment technique is Reinforcement Learning from Human Feedback (RLHF), "
            "introduced by OpenAI. The process trains a reward model on human preference comparisons "
            "(which response is better?), then uses PPO (Proximal Policy Optimization) to optimize the "
            "LLM against this reward model. Direct Preference Optimization (DPO), proposed by Rafailov "
            "et al., eliminates the need for a separate reward model by directly optimizing the LLM on "
            "preference pairs, simplifying the pipeline significantly. Constitutional AI (Anthropic) uses "
            "the model itself to judge outputs against a set of principles, enabling scalable oversight. "
            "RLAIF (RL from AI Feedback) uses stronger models to provide feedback for weaker ones. "
            "Key alignment challenges include reward hacking (the model exploits the reward function), "
            "sycophancy (agreeing with the user even when wrong), and specification gaming. The field "
            "of mechanistic interpretability aims to understand what's happening inside the model, using "
            "techniques like sparse autoencoders to identify interpretable features in activations."
        ),
        "metadata": {
            "topic": "alignment",
            "category": "AI",
            "difficulty": "advanced",
            "year": 2025,
            "author": "Dr. Jan Leike",
        },
    },
    {
        "text": (
            "AI agents are LLM-based systems that can autonomously plan, reason, and take actions to "
            "accomplish goals. Unlike simple chatbots that respond to single queries, agents maintain "
            "state across interactions, use tools (web search, code execution, APIs), and break complex "
            "tasks into subtasks. The ReAct framework combines reasoning traces ('I need to search for X') "
            "with actions ('calling search API'), creating an observe-think-act loop. Tool-use architectures "
            "give agents access to calculators, web browsers, databases, and code interpreters. Planning "
            "strategies include task decomposition (breaking goals into subtasks), reflection (evaluating "
            "and correcting previous actions), and multi-agent collaboration where specialized agents "
            "work together. Frameworks like LangChain, LangGraph, CrewAI, and AutoGen provide building "
            "blocks for constructing agents. Real-world agent applications include autonomous coding "
            "(Devin, SWE-Agent), research assistants (Perplexity), and workflow automation. Key challenges "
            "include error accumulation over long action sequences, hallucinated tool calls, and the "
            "difficulty of evaluating open-ended agentic behavior."
        ),
        "metadata": {
            "topic": "ai_agents",
            "category": "AI",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Dr. Shunyu Yao",
        },
    },
    {
        "text": (
            "Function calling enables LLMs to interact with external systems by generating structured "
            "tool invocations. Instead of producing free-form text, the model outputs a JSON object "
            "specifying a function name and arguments, which the application then executes. OpenAI "
            "pioneered this with their function calling API, and it has since been adopted by Anthropic "
            "(tool use), Google (function declarations), and open-source models. The MCP (Model Context "
            "Protocol), introduced by Anthropic, standardizes how AI models connect to external data "
            "sources and tools, providing a universal interface similar to how USB standardized hardware "
            "connections. In practice, function calling powers everything from RAG retrieval to database "
            "queries to API integrations. The model learns to select appropriate tools and generate valid "
            "arguments through training on tool-use examples. Parallel function calling allows multiple "
            "tools to be invoked simultaneously, while sequential calling enables multi-step workflows "
            "where each tool's output informs the next call. Constrained decoding techniques ensure "
            "the model produces valid JSON conforming to the tool's schema."
        ),
        "metadata": {
            "topic": "function_calling",
            "category": "AI",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Dr. Lilian Weng",
        },
    },
    {
        "text": (
            "LLM inference optimization is critical because serving large models is expensive — generating "
            "tokens requires sequential forward passes through billions of parameters. KV-cache stores "
            "precomputed key-value attention states from previous tokens, avoiding redundant computation "
            "during autoregressive generation. Quantization reduces model precision from float16 to int8 "
            "or int4, cutting memory usage by 2-4x with minimal quality loss. GPTQ, AWQ, and GGUF are "
            "popular quantization formats. Speculative decoding uses a smaller 'draft' model to propose "
            "multiple tokens, then the larger model verifies them in a single forward pass — achieving "
            "2-3x speedups. Continuous batching (used by vLLM and TensorRT-LLM) dynamically groups "
            "requests to maximize GPU utilization. PagedAttention (from vLLM) manages KV-cache memory "
            "like virtual memory pages, eliminating fragmentation. Mixture of Experts (MoE) architectures, "
            "used by Mixtral and GPT-4, activate only a subset of parameters per token, reducing compute "
            "cost while maintaining model capacity. Serving frameworks like vLLM, TGI (Text Generation "
            "Inference), and Ollama handle these optimizations behind a simple API."
        ),
        "metadata": {
            "topic": "inference_optimization",
            "category": "AI",
            "difficulty": "advanced",
            "year": 2025,
            "author": "Dr. Woosuk Kwon",
        },
    },
    {
        "text": (
            "Open-source LLMs have democratized access to powerful language models. Meta's Llama series "
            "(Llama, Llama 2, Llama 3) released model weights that catalyzed an explosion of innovation. "
            "Mistral AI's models (Mistral 7B, Mixtral 8x7B) introduced efficient architectures with "
            "sliding window attention and mixture of experts. Google's Gemma models provide strong "
            "performance at small sizes. DeepSeek's series demonstrated competitive performance with "
            "novel training approaches including DeepSeek-V3's multi-head latent attention and auxiliary-"
            "loss-free load balancing for MoE. Qwen (Alibaba) and Yi (01.AI) pushed multilingual "
            "capabilities. The open-source ecosystem includes fine-tuning tools (Axolotl, LLaMA-Factory), "
            "inference servers (vLLM, Ollama, llama.cpp), evaluation frameworks (lm-eval-harness, MMLU), "
            "and model hubs (Hugging Face). Running models locally has become practical even on consumer "
            "hardware through quantization — a 7B parameter model quantized to 4-bit fits in 4GB of RAM "
            "and runs on a MacBook. This has enabled private, offline AI that doesn't depend on API providers."
        ),
        "metadata": {
            "topic": "open_source_llms",
            "category": "AI",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Dr. Hugo Touvron",
        },
    },
    {
        "text": (
            "Multimodal AI models process and generate across multiple modalities — text, images, audio, "
            "and video. Vision-Language Models (VLMs) like GPT-4V, Claude 3's vision, and Gemini natively "
            "understand images alongside text. The architecture typically connects a vision encoder "
            "(like CLIP's ViT) to an LLM through a projection layer that maps visual features into the "
            "language model's embedding space. Training involves image-text pairs where the model learns "
            "to describe, reason about, and answer questions about visual content. Diffusion models "
            "(Stable Diffusion, DALL-E 3, Midjourney) generate images by learning to reverse a gradual "
            "noising process — starting from random noise and iteratively denoising toward a coherent "
            "image guided by text conditioning. Video generation models (Sora, Runway Gen-3) extend "
            "this to temporal sequences. Audio models (Whisper for transcription, Bark and ElevenLabs "
            "for synthesis) handle speech understanding and generation. The trend toward 'omnimodal' "
            "models that natively handle all modalities in a single architecture represents the next "
            "frontier in AI capabilities."
        ),
        "metadata": {
            "topic": "multimodal_ai",
            "category": "AI",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Dr. Alec Radford",
        },
    },
    {
        "text": (
            "Evaluating LLMs is notoriously difficult because there is no single metric that captures "
            "overall model quality. Standard benchmarks include MMLU (massive multitask language "
            "understanding covering 57 subjects), HumanEval (code generation), GSM8K (grade school math "
            "reasoning), HellaSwag (commonsense reasoning), and MT-Bench (multi-turn conversation quality "
            "judged by GPT-4). The Chatbot Arena by LMSYS uses ELO ratings from blind human comparisons "
            "to rank models, considered the most reliable quality signal. However, benchmark saturation "
            "is a growing concern — models increasingly 'game' benchmarks through training data contamination "
            "or overftting to benchmark-style questions. LLM-as-a-judge, where a strong model evaluates "
            "outputs of other models, has become a practical proxy for human evaluation. Red-teaming "
            "systematically probes models for harmful outputs, jailbreaks, and safety failures. "
            "Constitutional AI and guardrail models (like Llama Guard) add safety layers. The gap between "
            "benchmark performance and real-world usefulness remains significant — a model scoring well "
            "on MMLU may still produce poor results on your specific use case."
        ),
        "metadata": {
            "topic": "evaluation_benchmarks",
            "category": "AI",
            "difficulty": "intermediate",
            "year": 2025,
            "author": "Dr. Percy Liang",
        },
    },
]
