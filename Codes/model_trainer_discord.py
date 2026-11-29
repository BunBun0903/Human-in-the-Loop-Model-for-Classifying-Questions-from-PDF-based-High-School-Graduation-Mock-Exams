import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
import list_of_elements
import rect_processor
import numpy as np
from sklearn.linear_model import SGDClassifier
import pickle
import data_collector
from datetime import timedelta

from tensorConverter import cleanEmbed

import folder_sorting

load_dotenv(Path(__file__).resolve().with_name(".env"))

DISCORD_TOKEN: str = os.getenv("DISCORD_TOKEN", "")
TARGET_CHANNEL_ID: int = int(os.getenv("TARGET_CHANNEL_ID", "0"))
STATUS_CHANNEL_ID: int = int(os.getenv("STATUS_CHANNEL_ID", "0"))

possible_answer: list[str] = list_of_elements.elements
_processing_lock = asyncio.Lock() # các lần gửi sau sẽ chờ tới lượt 

x_input: str = ""       # path ảnh hiện tại
text: str = ""
y_predict=[]    # nhãn model dự đoán
y_answer=[] 
temp_array_question = []# nhãn người dùng nhập
model_validation = 1

model = SGDClassifier(loss="log_loss")


def feed(x: str, y: str) -> None:
    try:
        model.partial_fit(x,y,possible_answer)
    except:
        print("Không thể feed x và y")
    else:
        print("Đã feed x và y")


def save_model() -> bool:
    """Lưu model – trả về True nếu thành công."""
    try:
        with open("./Model/model.pkl", "wb") as f:
            pickle.dump(model, f)
        print("[save_model] gọi hàm lưu model …")
    except Exception:
        return False
    return True          # ← thay bằng logic thực


def load_model() -> bool:
    """Tải model – trả về True nếu thành công."""
    global model
    try:
        with open("./Model/model.pkl", "rb") as f:
            model = pickle.load(f)
        print("[load_model] gọi hàm tải model …")
    except (FileNotFoundError, pickle.UnpicklingError, EOFError):
        return False
    return True     

import discord

intents = discord.Intents.default()
intents.message_content = True

client = discord.Client(intents=intents)

# Embed Discord
targetChannel = 0
check = '✅'
cross = '❌'

questionArray = []

@client.event
async def on_ready():
    global targetChannel
    targetChannel = client.get_channel(TARGET_CHANNEL_ID)
    channel = client.get_channel(STATUS_CHANNEL_ID)
    if load_model():
        await channel.send(content="Sắp xếp trả lời ngắn đã tỉnh.", delete_after=5.0)
    else:
        await channel.send(content="Sắp xếp trả lời ngắn đã tỉnh. Nhưng model chưa được load", delete_after=5.0)

@client.event
async def on_message(message):
    if message.author == client.user:
        return

    try:
        if message.attachments[0].content_type == "application/pdf":
            await targetChannel.send("Đã nhận được file", delete_after=3.0)  
            async with _processing_lock:   # các lần gửi sau sẽ chờ tới lượt (FIFO)
                await FIFO_pdf(list(message.attachments))
    except:
        pass
    
    match message.content:            
        case "save":
            if save_model():
                await message.channel.send("Đã lưu lại lượt sắp xếp hôm nay.", delete_after=5.0)
            else:
                await message.channel.send("Chưa lưu lại lượt sắp xếp hôm nay.", delete_after=5.0)
            if data_collector.save_data():
                await message.channel.send("Đã lưu lại dữ liệu hôm nay.", delete_after=5.0)
            else:
                await message.channel.send("Chưa lưu lại dữ liệu hôm nay.", delete_after=5.0)

async def FIFO_pdf(pdf_array):
    if pdf_array == []:
        await targetChannel.send("Đã hoàn thành tác vụ", delete_after=3.0)
        return
    temp_array = pdf_array
    file = temp_array.pop(0)
    if file.content_type != "application/pdf":
        await targetChannel.send(f"File hiện tại không phải pdf, còn {len(pdf_array)} file.", delete_after=3.0)
        return (await FIFO_pdf(temp_array))
    await targetChannel.send("Đang thực hiện tác file thứ nhất", delete_after=3.0)
    doc,array = await rect_processor.queueingQuestionRect(await file.read(),"pdf")
    questionQueue = await rect_processor.getQuestionsArray(doc,array) 
    await FIFO_question(questionQueue) 
    await targetChannel.send(f"Đã hoàn thành file pdf này. Còn {len(pdf_array)} file.", delete_after=3.0)
    return(await FIFO_pdf(temp_array))
    

async def FIFO_question(question_array):
    if question_array == []:
        return
    global x_input,y_predict,y_answer,temp_array_question,text
    temp_array_question = question_array
    question = temp_array_question.pop(0)
    text = question
    x_embed = await asyncio.to_thread(cleanEmbed,question)
    x_input = to_features(x_embed)
    if hasattr(model, "classes_"):
        try:
            y_predict = model.predict(x_input)
        except:
            y_predict = ["vui lòng bỏ qua"]
    else: 
        y_predict = [""]
        await targetChannel.send(content=text,delete_after=20.0)
        await no(None)
        return
        
    predictionEmbed = discord.Embed(
    title="KẾT QUẢ DỰ ĐOÁN",
    description=f"Đây là {y_predict[0]}\n{question}",
    
    )

    predictionMessage = await targetChannel.send(embed=predictionEmbed)
    
    await predictionMessage.add_reaction('🙅‍♂️')
    await predictionMessage.add_reaction('✅')
    await predictionMessage.add_reaction('❌')
    
    reaction,user = await client.wait_for(
        'reaction_add',
        check=lambda r, u: u != client.user
        and r.message.id == predictionMessage.id
        and str(r.emoji) in ('🙅‍♂️', '✅', '❌'),
    )

        
    
    match str(reaction.emoji):
        case '🙅‍♂️':
            await reset(predictionMessage)

        case '✅':
            await yes(predictionMessage)
            
        case '❌':
            await no(predictionMessage)

async def yes(currentMessage):
    global x_input, y_predict, text
    await data_gather(text,"",y_predict[0],y_predict[0])
    feed(x_input,y_predict)
    await reset(currentMessage)


            
async def no(currentMessage):
    global x_input, y_predict, y_answer, text
    
    try:
        await currentMessage.delete(delay=5.0)
    except Exception:
        pass
    finally:
        
        targetChoicesPoll = discord.Poll(
        question="Bạn chọn mục nào?",
        duration=timedelta(hours=24),
        multiple=False,
    )

        for item in possible_answer:
            targetChoicesPoll.add_answer(text=item)

        targetChoicesMessage = await targetChannel.send(poll=targetChoicesPoll)
        await targetChoicesMessage.add_reaction('🙅‍♂️')
            
        vote_task = asyncio.create_task(client.wait_for(
            'raw_poll_vote_add',
            check=lambda p: p.message_id == targetChoicesMessage.id
            and p.user_id != client.user.id,
        ))
        skip_task = asyncio.create_task(client.wait_for(
            'reaction_add',
            check=lambda r, u: u != client.user
            and r.message.id == targetChoicesMessage.id
            and str(r.emoji) == '🙅‍♂️',
        ))
        done, pending = await asyncio.wait(
            {vote_task, skip_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()

        if vote_task in done:
            payload = vote_task.result()
            selected_item = targetChoicesMessage.poll.get_answer(payload.answer_id).text            
            y_answer=[selected_item]
            print(f'y predict la {y_predict}')
            await data_gather(text,"",y_answer[0],y_predict[0])
            feed(x_input,y_answer)
        
        await reset(targetChoicesMessage)
    

async def reset(message):
    print("đã reset")
    global x_input, y_predict,y_answer,temp_array_question
    x_input= ""       # path ảnh hiện tại
    y_predict= []     # nhãn model dự đoán
    y_answer= []  
    if message.poll:
        await message.end_poll()
    await message.delete()
    return(await FIFO_question(temp_array_question))
    
        
def to_features(embedding) -> np.ndarray | None:
    """Chuyển output của cleanEmbed() (tensor 1x768) thành mảng numpy 2 chiều."""
    if embedding is None or isinstance(embedding, str):
        return None          # cleanEmbed trả về "" khi lỗi
    try:
        if hasattr(embedding, "detach"):
            embedding = embedding.detach().cpu().numpy()
        x = np.asarray(embedding, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.size == 0 or not np.all(np.isfinite(x)):
            return None
        return x
    except Exception:
        return None



async def data_gather(name,source,target,prediction):
    if data_collector.data_gather(name,source,target,prediction):
        message = await targetChannel.send(content="Đã lưu dữ liệu thành công!",delete_after=3.0)
    else:
        message = await targetChannel.send(content="Lưu dữ liệu không thành công.",delete_after=3.0)
     
    

client.run(DISCORD_TOKEN)

