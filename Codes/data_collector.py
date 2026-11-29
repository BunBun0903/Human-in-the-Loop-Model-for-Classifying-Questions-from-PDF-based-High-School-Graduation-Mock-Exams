    
    
import pandas as pd
from datetime import datetime
import os

# ==========================================
# 1. Khởi tạo ID dựa trên năm-tháng-ngày-giây
# ==========================================
def generate_id():
    return datetime.now().strftime("%Y%m%d%H%M%S")


# ==========================================
# 2. Load DataFrame nếu file đã tồn tại
#    Nếu chưa có -> tạo DataFrame mới
# ==========================================
file_path = "data.json"


columns = ["id","name","source","target","prediction"]


if os.path.exists(file_path):
    df = pd.read_json(file_path)
else:
    df = pd.DataFrame(columns=columns)

def data_gather(name,source,target,prediction):
    print(f"Kết quả thu đượcL:{target}, kết quả đoán được:{prediction}")
    new_data = {
        "id": generate_id(),
        "name":name,
        "source": source,
        "target": target,
        "prediction": prediction
    }
    df.loc[len(df)] = new_data
    return True

# ==========================================
# 4. Lưu DataFrame dưới dạng JSON
# ==========================================
def save_data():
    df.to_json(
        file_path,
        orient="records",
        force_ascii=False,
        indent=4
    )
    return True