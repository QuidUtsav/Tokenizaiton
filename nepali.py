from transformers import BertTokenizer, AutoTokenizer

bert = BertTokenizer.from_pretrained('bert-base-uncased')
mbert = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')

text = "म काठमाडौंमा बस्छु"
print("BERT:  ", bert.tokenize(text))
print("mBERT: ", mbert.tokenize(text))