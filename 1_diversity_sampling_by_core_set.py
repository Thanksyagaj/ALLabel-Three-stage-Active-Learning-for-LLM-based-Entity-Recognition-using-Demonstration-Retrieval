import json


def read_rank_data(rank_file):
    with open(rank_file, "r", encoding="utf-8") as f:
        rank_data = json.load(f)
    return rank_data


def first_similary_top_rank(rank_data, top_num):
    all_score_test = []
    for item in rank_data:
        max_index = len(item['rank']) - 1

        
        top_similarities = [score['similarity'] for score in item['rank'][:max_index]]

        
        info = {
            "paragraph_index": item["paragraph_index"],
            "score": sum(top_similarities) / len(top_similarities) if top_similarities else 0
        }
        all_score_test.append(info)

    top_n_list = sorted(all_score_test, key=lambda x: x['score'], reverse=False)[:top_num]
    return top_n_list

def min_similary_filter(exist_index_list, need_index_list, rank_data):
    min_max_similarity = float('inf')  
    min_index = -1  
    for item in need_index_list:
        
        score_list = [
            score_dict['similarity'] for score_dict in rank_data[item]['rank']
            if score_dict['paragraph_index'] in exist_index_list
        ]
        if score_list:
            
            max_similarity = max(score_list)
            
            if max_similarity < min_max_similarity:
                min_max_similarity = max_similarity
                min_index = item
    return (min_index, min_max_similarity)


def compute_range(init_list, top_num, rank_data):
    init_index_list = [item['paragraph_index'] for item in init_list]
    while len(init_index_list) < top_num:
        need_index_list = [item['paragraph_index'] for item in rank_data if item['paragraph_index'] not in init_index_list]
        min_index, _ = min_similary_filter(init_index_list, need_index_list, rank_data)
        if min_index == -1:  # No more items to select
            break
        init_index_list.append(min_index)
    return init_index_list

if __name__ == '__main__':
    rank_file = 'bm25_rank.json'
    top_num = 50

    rank_data = read_rank_data(rank_file)
    top_list = first_similary_top_rank(rank_data, 3)
    need_index_list = compute_range(init_list=top_list, top_num=top_num, rank_data=rank_data)
    print(f"Top {top_num} indices: {need_index_list}")
