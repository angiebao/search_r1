DATA_DIR=${DATA_DIR:-data/hotpot_citesearch}
INDEX_PATH=${INDEX_PATH:-$DATA_DIR/index/bm25}
CORPUS_PATH=${CORPUS_PATH:-$DATA_DIR/corpus.jsonl}
TOPK=${TOPK:-5}

python search_r1/search/retrieval_server.py \
    --index_path "$INDEX_PATH" \
    --corpus_path "$CORPUS_PATH" \
    --topk "$TOPK" \
    --retriever_name bm25
