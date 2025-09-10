## **ALLabel: Three-stage Active Learning for LLM-based Entity Recognition using Demonstration Retrieval**

This repository implements a **three-stage active learning pipeline** for constructing an optimal retrieval corpus under a fixed annotation budget **M**.  
The framework sequentially applies **diversity sampling, similarity sampling, and uncertainty sampling** to identify the most informative examples.

---

## 📂 Project Structure

```
├── 1_diversity_sampling_by_core_set.py  
    # Stage 1: Perform diversity sampling with the core-set algorithm on the entire dataset, 
    # selecting 1/5M examples.

├── 2_pool_construction.py  
    # Stage 2: Build the candidate pool by scoring all remaining unlabeled samples 
    # and record the process.

├── 2_paragraph_rank.py  
    # Stage 2: Select the top 3/5M samples ranked by the sum_rank metric. 
    # Merge them with Stage 1 results → D_1.

├── 2_to_3_find_best_answer_for_each_test_point.py  
    # Transition to Stage 3: For each unlabeled sample in rank.json, 
    # find the intersection with D_1 and record min_index (best retrievable example).

├── 3_weak_test_points_selection.py  
    # Stage 3: Select the top M/5 test queries ranked by min_index, denoted as weak_test_points.

├── 3_rank_json_construction.py  
    # Stage 3: In rank.json, keep only dictionaries for weak_test_points, 
    # and remove entries corresponding to D_1.

├── 3_pool_construction.py  
    # Stage 3: Build the candidate pool.

├── 3_paragraph_rank.py  
    # Stage 3: Select the top 1/5M samples ranked by sum_rank → D_2.
```

Finally, the **union of D_1 and D_2** is the optimal retrieval corpus when the maximum annotation budget is **M**.  

---

## 🔄 Pipeline Overview

1. **Stage 1 (Diversity Sampling)**  
   - Use a warm-start core-set based strategy to select diverse examples.  

2. **Stage 2 (Ranking & Pooling)**  
   - Score remaining samples, rank by `sum_rank`, and build `D_1`.  

3. **Stage 3 (Weak Test Points & Refinement)**  
   - Identify weak test queries, refine the ranking, and build `D_2`.  

4. **Final Corpus**  
   - `D_1 ∪ D_2` = optimal retrieval corpus under budget **M**.  

---

## 📖 Citation

If you use this repository in your research, please cite:  

```
@misc{chen2025allabelthreestageactivelearning,
      title={ALLabel: Three-stage Active Learning for LLM-based Entity Recognition using Demonstration Retrieval}, 
      author={Zihan Chen and Lei Shi and Weize Wu and Qiji Zhou and Yue Zhang},
      year={2025},
      eprint={2509.07512},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2509.07512}, 
}
```

