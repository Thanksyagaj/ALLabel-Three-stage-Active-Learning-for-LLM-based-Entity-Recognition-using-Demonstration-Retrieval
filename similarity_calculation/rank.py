import bm25
from typing import List
import numpy as np
import json

bm25_ranker = None
STRING_KEY = "paragraph"
ID_KEY = "mof_id"
def split_text(text:str)->List[str]:
    """
    Split text into list, in order to generate corpus.

    Args:    
        text: a string.    
    Returns:    
        a list of splited words.
    """
    return text.split()

def init_bm25(paragraphs):
    global bm25_ranker
    bm25_ranker = bm25.BM25Okapi([split_text(p) for p in paragraphs])

def get_scores(query:str)->List:
    query = split_text(query)
    term_scores = np.array(bm25_ranker.get_q_scores(query))
    scores = bm25_ranker.get_scores(query)
    return term_scores, scores

def rank_by_bm25(queries:List[dict], documents:List[dict]):
    document_texts = [document[STRING_KEY] for document in documents]
    init_bm25(document_texts)

    scores = []
    for query in queries:
        p = query[STRING_KEY]
        query_splited_text = split_text(p)
        term_scores, p_scores = get_scores(p)
        
        assert (term_scores.sum(axis=0) == p_scores).all()
        assert len(term_scores) == len(query_splited_text)

        rank = []
        for document_index in range(len(documents)):
            score_for_d = {
                ID_KEY: documents[document_index][ID_KEY],
                "score": p_scores[document_index]
            }
            term_and_scores_for_d = []
            sum_score = 0
            for term_index in range(len(query_splited_text)):
                term_and_scores_for_d.append(
                    term_scores[term_index][document_index]
                )
                sum_score += term_scores[term_index][document_index]
            assert sum_score == p_scores[document_index]
            score_for_d["term_scores"] = term_and_scores_for_d
            rank.append(score_for_d)

        # top_n = bm25_ranker.get_top_n(query, documents, len(documents))
        # assert top_n[0][ID_KEY] == query[ID_KEY], (top_n[0], query[ID_KEY])
        
        scores.append({
            ID_KEY: query[ID_KEY],
            "terms": query_splited_text,
            "rank": sorted(rank, key=lambda score:score["score"], reverse=True)
        })
    return scores

def rank_by_bert(queries:List[dict], documents:List[dict]):
    import bert
    from scipy import spatial
    document_texts = [document[STRING_KEY] for document in documents]

    scores = []
    for query in queries:
        query_text = query[STRING_KEY]

        rank = []
        for document_index in range(len(documents)):
            document_text = documents[document_index][STRING_KEY]
            score_for_d = {
                ID_KEY: documents[document_index][ID_KEY],
                "score": 1 - spatial.distance.cosine(
                    bert.get_bert_embedding(query_text),
                    bert.get_bert_embedding(document_text)
                )
            }
            rank.append(score_for_d)

        # top_n = bm25_ranker.get_top_n(query, documents, len(documents))
        # assert top_n[0][ID_KEY] == query[ID_KEY], (top_n[0], query[ID_KEY])
        
        scores.append({
            ID_KEY: query[ID_KEY],
            "rank": sorted(rank, key=lambda score:score["score"], reverse=True)
        })
    return scores

def clean_data(scores, queries, documents, replace_by_index=False):
    id_to_index = {}
    if replace_by_index:
        for index, query in enumerate(queries):
            id_to_index[query[ID_KEY]] = index 
        if queries != documents:
            for index, document in enumerate(documents):
                id_to_index[document[ID_KEY]] = index + len(queries)

    def get_id_or_index(id):
        if not replace_by_index:
            return id
        return id_to_index[id]

    cleaned_results = []
    for query in scores:
        cleaned_rank = []
        for document in query["rank"]:
            if document[ID_KEY] == query[ID_KEY]:
                continue
            cleaned_rank.append({
                "paragraph_index": get_id_or_index(document[ID_KEY]),
                "similarity": document["score"]
            })
        cleaned_results.append({
            "paragraph_index": get_id_or_index(query[ID_KEY]),
            "rank": cleaned_rank
        })
    return cleaned_results

def query_csd_document_csd():
    import json
    with open("CSD_annotated_data.json") as f:
        mofs = json.load(f)
    scores = rank_by_bm25(mofs, mofs)
    with open("bm25_rank.json", "w") as f:
        f.write(json.dumps(scores, indent=2, ensure_ascii=False))

        
def query_uio66_document_csd():
    import json
    with open("CSD_annotated_data.json") as f:
        csd_mofs = json.load(f)
    with open("UiO-66_annotated_data.json") as f:
        uio66_mofs = json.load(f)
        for mof in uio66_mofs:
            mof[ID_KEY] = mof["identifier"]
    scores = rank_by_bm25(uio66_mofs, csd_mofs)
    with open("rank.json", "w") as f:
        f.write(json.dumps(scores, indent=2, ensure_ascii=False))

def main():
    import json
    with open("SFTLLMs_formatted_all_data_modified.json") as f:
        train_mofs = json.load(f)
    with open("CSD_annotated_data.json") as f:
        test_mofs = json.load(f)
    scores = rank_by_bm25(test_mofs, train_mofs)
    with open("rank.json", "w") as f:
        f.write(json.dumps(scores, indent=2, ensure_ascii=False))
        
def rank_query_and_document(
    query_file_path: str,
    otuput_file: str,
    document_file_path: str=None,
    query_key: str=None,
    document_key: str=None,
    rank_method:str="bm25",
    replace_by_index:bool=False,
):
    with open(query_file_path) as f:
        queries = json.load(f)
    if query_key is not None:
        for query in queries:
            query[ID_KEY] = query[query_key]
    
    if document_file_path is None:
        documents = queries
    else:
        with open(document_file_path) as f:
            documents = json.load(f)
        if document_key is not None:
            for document in documents:
                document[ID_KEY] = document[document_key]
    
    if rank_method == "bm25":
        scores = rank_by_bm25(queries=queries, documents=documents)
        cleared_scores = clean_data(scores=scores, queries=queries, documents=documents, replace_by_index=replace_by_index)
    elif rank_method == "bert":
        scores = rank_by_bert(queries=queries, documents=documents)
        cleared_scores = clean_data(scores=scores, queries=queries, documents=documents, replace_by_index=replace_by_index)
    else:
        raise ValueError(rank_method)
    
    with open(otuput_file, "w") as f:
        f.write(json.dumps(cleared_scores, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    rank_query_and_document(
        query_file_path="CSD_annotated_data.json",
        otuput_file="temp.json",
    )