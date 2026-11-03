-- =============================================================================
-- LUMO Platform — PostgreSQL 16 + pgvector Initialization
-- Owner: Prince Verma | ProjectX Hub (https://projectxhub.in)
-- =============================================================================

-- Enable UUID generation utilities
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Enable cryptographic functions
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Enable pgvector for self-hosted document RAG and long-term memory embeddings
CREATE EXTENSION IF NOT EXISTS "vector";
