README.txt
Fraud Detection - Isolation Forest

A project I made to practice machine learning by detecting suspicious
transactions using an algorithm called Isolation Forest. The script
generates fake transaction data, then the model tries to flag anything
that looks unusual like really high amounts, odd hours, or too many
transactions in a short window.

About 3% of the data is injected with fake anomalies on purpose so
you can see how well the model catches them. The flagged transactions
get saved to a separate CSV file for review.

Language: Python
Libraries: numpy and pandas (creating and handling the data),
           scikit-learn / sklearn (running the Isolation Forest model),
           pathlib (managing file paths for saving the CSV files)

Notes:
- Two CSV files get created in the data folder when you run it.
- transactions.csv is the full dataset, transactions_to_audit.csv
  is just the flagged suspicious ones.
- The data is randomly generated each run but seeded so results
  are consistent.
