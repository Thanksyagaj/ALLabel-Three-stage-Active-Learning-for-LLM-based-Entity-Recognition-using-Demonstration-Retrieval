import json


def get_top_n_paragraph_indices(input_file_name, n):

    with open(input_file_name, 'r') as f:
        data = json.load(f)


    sorted_data = sorted(data, key=lambda x: x['min_index'], reverse=True)


    top_n_paragraph_indices = [entry['paragraph_index'] for entry in sorted_data[:n]]


    print("Top", n, "weakest test points:", top_n_paragraph_indices)



input_file_name = 'CSD_dataset/SFTLLMs_best_answers.json'
n = int(input("Please input the sampling size of the uncertainty sampling stage:"))
get_top_n_paragraph_indices(input_file_name, n)
