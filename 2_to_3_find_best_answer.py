import json


def find_min_index_blocks(rank_file, selected_samples_indices, output_file='CSD_Dataset/best_answer.json'):

    with open(rank_file, 'r') as f:
        ranks = json.load(f)


    selected_samples_indices_set = set(selected_samples_indices)


    result = []

    for entry in ranks:
        paragraph_index = entry['paragraph_index']


        min_index_block = None
        min_index = None


        for idx, item in enumerate(entry['rank']):
            if item['paragraph_index'] in selected_samples_indices_set:
                min_index_block = item
                min_index = idx
                break


        result.append({
            "paragraph_index": paragraph_index,
            "min_index_block": min_index_block,
            "min_index": min_index
        })


    with open(output_file, 'w') as f:
        json.dump(result, f, indent=4)

    print(f"Results have been saved to {output_file}")



selected_samples_indices = list(map(int, input("Please input the comma-separated sequence of selected_samples_indices:").split(',')))
find_min_index_blocks('CSD_Dataset/bSFTLLMs_rank_cleaned.json', selected_samples_indices)
