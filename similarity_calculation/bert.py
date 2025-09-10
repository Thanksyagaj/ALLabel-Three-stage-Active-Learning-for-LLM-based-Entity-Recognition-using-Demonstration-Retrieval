from transformers import BertTokenizer, BertModel, logging
import torch

logging.set_verbosity_error()
import os
os.environ['http_proxy'] = 'http://127.0.0.1:7890'
os.environ['https_proxy'] = 'http://127.0.0.1:7890'
os.environ["TOKENIZERS_PARALLELISM"] = "false"

bert_model_path = "bert-base-uncased"
bert_tokenizer = BertTokenizer.from_pretrained(bert_model_path)
bert_model = BertModel.from_pretrained(bert_model_path).cuda()

text_to_bert_embedding = {}
def get_bert_embedding(text):
    if text in text_to_bert_embedding:
        return text_to_bert_embedding[text]
    encoded_input = bert_tokenizer.encode(text, truncation=True, max_length=512)
    with torch.no_grad():
        output = bert_model(torch.tensor([encoded_input]).cuda())
    embedding = torch.mean(output[0], dim=1).squeeze().cpu().numpy()
    text_to_bert_embedding[text] = embedding
    return embedding
