"""
Structured understanding of the Redrob "Senior AI Engineer — Founding Team" JD.

This is NOT a keyword bag. It is a hand-distilled requirement model built by
actually reading the JD (including the "final note for hackathon participants"
section, which explicitly tells us the trap: keyword-stuffed off-role profiles
should NOT win, and a Tier-5 candidate without buzzwords but with real shipped
systems SHOULD win).

Every concept below maps to *evidence patterns* we look for in free text and
structured fields, not literal substring matches on a skill name.
"""

# ---------------------------------------------------------------------------
# 1. Concept lexicons (each concept = canonical name -> surface forms / synonyms
#    we will match against, case-insensitively, as substrings or skill names).
#    These are used for BOTH the candidate's `skills[]` array AND free text
#    (summary, headline, career_history descriptions) so a candidate who never
#    used the literal word "RAG" but describes building a recommendation
#    system still scores on "retrieval/ranking systems".
# ---------------------------------------------------------------------------

MUST_HAVE_CONCEPTS = {
    "embeddings": [
        "embedding", "embeddings", "sentence-transformers", "sentence transformers",
        "openai embeddings", "bge", "e5 embedding", "dense retrieval", "semantic search",
    ],
    "retrieval_rag": [
        "retrieval-augmented", "rag", "nearest neighbor search", "ann search", "vector search",
        "information retrieval",
    ],
    "vector_db": [
        "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "faiss",
        "vector database", "vector db",
    ],
    "hybrid_search_bm25": [
        "hybrid search", "hybrid retrieval", "bm25", "sparse retrieval", "lexical search",
    ],
    "python_strength": ["python"],
    "ranking_eval_metrics": [
        "ndcg", "mrr", "map@", "mean average precision", "mean reciprocal rank", "ranking metrics",
    ],
    "ab_testing_offline_eval": [
        "a/b test", "ab test", "offline evaluation", "online evaluation", "evaluation framework",
        "offline-to-online correlation",
    ],
    "learning_to_rank": ["learning to rank", "ltr", "lambdamart", "neural ranking"],
}

NICE_TO_HAVE_CONCEPTS = {
    "llm_finetuning": ["lora", "qlora", "peft", "fine-tuning", "finetuning", "fine tune"],
    "learning_to_rank_models": ["xgboost", "learning-to-rank", "ltr model", "lambdamart", "neural ranking"],
    "hr_tech_domain": ["hr-tech", "hr tech", "recruiting tech", "talent marketplace", "ats", "recruitment platform", "job marketplace"],
    "distributed_systems": ["distributed system", "kubernetes", "large-scale inference", "high-throughput", "low-latency serving", "model serving", "scalability"],
    "open_source": ["open-source", "open source contribut", "github star", "published paper", "conference talk"],
}

# Things that count as "production ML/AI at a product company" career signal
PRODUCTION_ML_SIGNALS = [
    "recommendation system", "recommender system", "search ranking", "search relevance",
    "ranking system", "matching system", "personalization", "ctr prediction",
    "click-through", "feature store", "production model", "deployed model",
    "real-time inference", "model in production", "search infrastructure",
    "retrieval system", "query understanding", "nlp pipeline", "information retrieval",
]

RESEARCH_ONLY_SIGNALS = [
    "research scientist", "research assistant", "phd", "postdoc", "academic lab",
    "research lab", "published research", "research intern",
]

CV_SPEECH_ROBOTICS_SIGNALS = [
    "computer vision", "image classification", "object detection", "speech recognition",
    "robotics", "autonomous", "lidar", "slam", "asr", "text-to-speech", "tts",
]
NLP_IR_SIGNALS = [
    "nlp", "natural language processing", "information retrieval", "search", "ranking",
    "retrieval", "text classification", "language model", "llm",
]

FRAMEWORK_TUTORIAL_SIGNALS = [
    "langchain tutorial", "how i used", "demo app", "weekend project", "toy project",
]

LEADERSHIP_TITLES_NO_CODE = ["architect", "tech lead", "engineering manager", "director", "vp engineering", "head of engineering"]

CONSULTING_FIRMS = ["tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
                     "tata consultancy", "mindtree", "hcl", "tech mahindra", "ltimindtree"]

JOB_HOPPER_TITLE_LADDER = ["senior", "staff", "principal", "lead"]

# Engineering-relevant titles. Title "Marketing Manager" with skills listing RAG/Pinecone
# is the literal trap example called out in the JD's hackathon note.
RELEVANT_TITLE_KEYWORDS = [
    "engineer", "scientist", "developer", "researcher", "architect", "ml", "ai",
    "data scien", "machine learning", "applied scientist", "research scientist",
]

# ---------------------------------------------------------------------------
# 2. Structured "ideal candidate" envelope (from the JD's own framing)
# ---------------------------------------------------------------------------

IDEAL_YOE_MIN, IDEAL_YOE_MAX = 5, 9          # soft band, not a hard cutoff
SOFT_YOE_MIN, SOFT_YOE_MAX = 3, 12           # outside this, increasingly unlikely but not zero

PREFERRED_LOCATIONS = ["pune", "noida", "hyderabad", "mumbai", "delhi", "ncr", "gurgaon", "gurugram"]
PREFERRED_COUNTRY = "india"

PREFERRED_NOTICE_DAYS_MAX_GOOD = 30   # sub-30-day strongly preferred
PREFERRED_NOTICE_DAYS_HARD_CAP = 90   # above this, penalize harder

RECENT_AI_ONLY_MONTHS_THRESHOLD = 12  # "under 12 months using LangChain+OpenAI" = disqualifying pattern
LEADERSHIP_NO_CODE_MONTHS_THRESHOLD = 18

JD_FULL_TEXT_FILE = "docs/job_description.txt"
