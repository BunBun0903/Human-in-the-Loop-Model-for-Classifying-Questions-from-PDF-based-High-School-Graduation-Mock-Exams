
import re
import torch
from pyvi import ViTokenizer

from transformers import AutoModel, AutoTokenizer

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0] #First element of model_output contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
model = AutoModel.from_pretrained("vinai/phobert-base")

def cleanEmbed(source:str):
    regex_text = re.sub(r"[^a-zA-Z\n. àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]", "", source).replace('\n',' ')
    target_tokenized=ViTokenizer.tokenize(regex_text)
    try:
        input_token = tokenizer(target_tokenized,padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            outputs = model(**input_token)
            embedding = mean_pooling(outputs, input_token['attention_mask'])
    
    except:
        print("Không thể quy đổi path sang embedding")
        return ""
    else:
        print("Đã quy đổi path sang embedding")
        return embedding