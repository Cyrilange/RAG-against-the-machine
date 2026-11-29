29/11/2026


./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  datasets_public/public/AnsweredQuestions/dataset_docs_public.json \
  --k 5 --max_context_length 2000
Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.590 (59.0%)
📈 Recall@3: 0.780 (78.0%)
📈 Recall@5: 0.850 (85.0%)
📈 Recall@10: 0.850 (85.0%)
{'recall@1': 0.59, 'recall@3': 0.78, 'recall@5': 0.85, 'recall@10': 0.85}
csalamithome@penguin:~/RAG-against-the-machine$ ./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  datasets_public/public/AnsweredQuestions/dataset_code_public.json \
  --k 5 --max_context_length 2000
Student data is valid: True
Total number of questions: 99
Total number of questions with sources: 99
Total number of questions with student sources: 99

🎯 Evaluation Results
========================================
📊 Questions evaluated: 99
📈 Recall@1: 0.323 (32.3%)
📈 Recall@3: 0.424 (42.4%)
📈 Recall@5: 0.505 (50.5%)
📈 Recall@10: 0.505 (50.5%)
{'recall@1': 0.32323232323232326, 'recall@3': 0.42424242424242425, 'recall@5': 0.5050505050505051, 'recall@10': 0.5050505050505051}