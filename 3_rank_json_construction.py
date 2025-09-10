import json

def filter_and_delete(rank_file, weak_test_points, selected_samples_indices, output_file='CSD_dataset/SFTLLMs_phase_2_rank_cleaned.json'):

    with open(rank_file, 'r') as f:
        ranks = json.load(f)


    weak_test_points_set = set(weak_test_points)
    selected_samples_indices_set = set(selected_samples_indices)


    filtered_ranks = [
        entry for entry in ranks
        if entry['paragraph_index'] in weak_test_points_set
    ]


    for entry in filtered_ranks:
        entry['rank'] = [
            item for item in entry['rank']
            if item['paragraph_index'] not in selected_samples_indices_set
        ]


    with open(output_file, 'w') as f:
        json.dump(filtered_ranks, f, indent=4)

    print(f"Update results have been saved to {output_file}")


weak_test_points = list(map(int, input("Please input the comma-separated sequence of weak_test_points:").split(',')))


selected_samples_indices = list(map(int, input("Please input the comma-separated sequence of selected samples").split(',')))



filter_and_delete('CSD_dataset/SFTLLMs_rank_cleaned.json', weak_test_points, selected_samples_indices)
