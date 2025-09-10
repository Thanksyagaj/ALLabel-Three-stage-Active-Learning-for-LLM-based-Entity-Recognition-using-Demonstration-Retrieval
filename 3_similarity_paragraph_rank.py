import json

def get_top_paragraphs(input_file, x):

    with open(input_file, 'r') as f:
        data = json.load(f)


    sorted_data = sorted(data, key=lambda item: item['sum_rank'], reverse=True)


    top_paragraphs = sorted_data[:x]

    return top_paragraphs


x = int(input("Please input the demonstration pool size x:"))
top_paragraphs = get_top_paragraphs('ablation experiment/filtered_pool_construction.json', x)


id_sequence = [paragraph['paragraph_index'] for paragraph in top_paragraphs]
print(f"ID sequence of the top {x} samples: {id_sequence}")

for paragraph in top_paragraphs:
    print(f"sample_index: {paragraph['paragraph_index']}, sum_rank: {paragraph['sum_rank']}")