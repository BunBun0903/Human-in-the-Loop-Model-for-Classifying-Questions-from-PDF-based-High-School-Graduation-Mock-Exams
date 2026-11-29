import os
import list_of_elements
possible_folder: list[str] = list_of_elements.elements

parent_directory = "./sorted"
    
def Sort(oldpath:str,folderName:str):
    if folderName not in possible_folder:
        raise ValueError("Không trùng với tên file trong yêu cầu")
    name = os.path.basename(oldpath)
    folderPath = os.path.join(parent_directory, folderName)
    newPath = os.path.join(folderPath,name)
    os.makedirs(folderPath, exist_ok=True)
    os.replace(oldpath,newPath)
    return True