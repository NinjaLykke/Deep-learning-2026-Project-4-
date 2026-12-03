import matplotlib.pyplot as plt

methods = ["TF-IDF", "BM25", "DPR"]
color = ["red", "lightcoral", "orange"]

# The FiQa values for validation
tf_idf = {'recall': 0.17318730158730156, 'precision': 0.03900000000000001, 'MRR': 0.16472857142857147}
bm_25 = {'recall': 0.3313277278277279, 'precision': 0.07160000000000029, 'MRR': 0.3416515873015872}
dpr_15 = {'recall': 0.1230873015873016, 'precision': 0.027999999999999955, 'MRR': 0.10831666666666676}

values = [tf_idf['recall'], bm_25['recall'], dpr_15['recall']]

plt.bar(methods, values, color=color)
plt.ylabel("reacll@10")
plt.title("Validation Recall for FiQa")
plt.xticks(rotation=25, ha="right")
plt.savefig("fiqa_recall.png")
plt.show()

# the SQuAD values for validation

tf_idf = {'recall': 0.35931882686849576, 'precision': 0.03593188268685126, 'MRR': 0.13495138231893153}
bm_25 = {'recall': 0.7534531693472091, 'precision': 0.07534531693473155, 'MRR': 0.31413404213782786}
dpr_5 = {'recall': 0.30312204351939454, 'precision': 0.03031220435193986, 'MRR': 0.11009779850129925}

values = [tf_idf['recall'], bm_25['recall'], dpr_5['recall']]

plt.bar(methods, values, color=color)
plt.ylabel("reacll@10")
plt.title("Validation Recall SQuAD")
plt.xticks(rotation=25, ha="right")
plt.savefig("squad_recall.png")
plt.show()