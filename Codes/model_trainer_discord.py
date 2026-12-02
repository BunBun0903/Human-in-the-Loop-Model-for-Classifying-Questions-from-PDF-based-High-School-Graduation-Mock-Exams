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
MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().with_name("Model") / "model.pkl"))
 
possible_answer: list[str] = list_of_elements.elements
POLL_MAX_ANSWERS = 10
POLL_MAX_ANSWER_LENGTH = 55
_processing_lock = asyncio.Lock() # các lần gửi sau sẽ chờ tới lượt 
 
x_input: str = ""       # path ảnh hiện tại
text: str = ""
y_predict=[]    # nhãn model dự đoán
y_answer=[] 
temp_array_question = []# nhãn người dùng nhập
model_validation = 1
 
model = SGDClassifier(loss="log_loss")
 
 
def feed(x, y) -> None:
    try:
        model.partial_fit(x,y,possible_answer)
    except Exception as e:
        print(f"Không thể feed x và y: {type(e).__name__}: {e}")
    else:
        print("Đã feed x và y")
 
 
def save_model() -> bool:
    """Lưu model – trả về True nếu thành công."""
    try:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model, f)
        print("[save_model] gọi hàm lưu model …")
    except Exception:
        return False
    return True          # ← thay bằng logic thực
 
 
def load_model() -> bool:
    """Tải model – trả về True nếu thành công."""
    global model
    try:
        with open(MODEL_PATH, "rb") as f:
            loaded = pickle.load(f)
        print("[load_model] gọi hàm tải model …")
    except (FileNotFoundError, pickle.UnpicklingError, EOFError):
        return False
    if hasattr(loaded, "classes_") and set(loaded.classes_) != set(possible_answer):
        backup = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_{len(loaded.classes_)}_nhan{MODEL_PATH.suffix}")
        MODEL_PATH.replace(backup)
        print(f"[load_model] model cũ có {len(loaded.classes_)} nhãn, danh sách hiện tại có {len(possible_answer)} nhãn. Đã đổi tên model cũ thành {backup.name}")
        return False
    model = loaded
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
    if x_input is None:
        await targetChannel.send(content=f"Không tạo được embedding cho bài tập này, bỏ qua.\n{question[:1500]}", delete_after=10.0)
        return await FIFO_question(temp_array_question)
    if hasattr(model, "classes_"):
        try:
            y_predict = model.predict(x_input)
        except:
            y_predict = ["vui lòng bỏ qua"]
    else: 
        y_predict = [""]
        exerciseEmbed = discord.Embed(
            title="CHƯA CÓ MODEL",
            description=f"Hãy chọn nhãn cho bài tập này trong poll bên dưới\n{question[:3900]}",
        )
        exerciseMessage = await targetChannel.send(embed=exerciseEmbed)
        await no(exerciseMessage)
        return
        
    predictionEmbed = discord.Embed(
    title="KẾT QUẢ DỰ ĐOÁN",
    description=f"Đây là {y_predict[0]}\n{question[:3900]}",
    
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
    first_model = not hasattr(model, "classes_")
    pages = [possible_answer[i:i + POLL_MAX_ANSWERS] for i in range(0, len(possible_answer), POLL_MAX_ANSWERS)]
    poll_messages = {}
    try:
        for page_index, page in enumerate(pages):
            question_text = "Bạn chọn mục nào?"
            if len(pages) > 1:
                question_text = f"Bạn chọn mục nào? (trang {page_index + 1}/{len(pages)})"
            targetChoicesPoll = discord.Poll(
                question=question_text,
                duration=timedelta(hours=24),
                multiple=False,
            )
            for item in page:
                targetChoicesPoll.add_answer(text=item[:POLL_MAX_ANSWER_LENGTH])
            targetChoicesMessage = await targetChannel.send(poll=targetChoicesPoll)
            poll_messages[targetChoicesMessage.id] = (targetChoicesMessage, page)
            await targetChoicesMessage.add_reaction('🙅‍♂️')
        print(f"Đã gửi {len(poll_messages)} poll")
 
        vote_task = asyncio.create_task(client.wait_for(
            'raw_poll_vote_add',
            check=lambda p: p.message_id in poll_messages
            and p.user_id != client.user.id,
        ))
        skip_task = asyncio.create_task(client.wait_for(
            'reaction_add',
            check=lambda r, u: u != client.user
            and r.message.id in poll_messages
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
            voted_message, page = poll_messages[payload.message_id]
            selected_item = answer_to_label(voted_message, page, payload.answer_id)
            y_answer = [selected_item]
            print(f'y predict la {y_predict}')
            await data_gather(text, "", y_answer[0], y_predict[0])
            feed(x_input, y_answer)
            if first_model and hasattr(model, "classes_"):
                if save_model():
                    await targetChannel.send(content=f"Đã tạo và lưu model đầu tiên với nhãn: {selected_item}", delete_after=5.0)
                else:
                    await targetChannel.send(content="Đã tạo model đầu tiên nhưng chưa lưu được model.", delete_after=5.0)
    except Exception as e:
        print(f"Exception type: {type(e).__name__}")
        print(f"Exception message: {e}")
        await targetChannel.send(content=f"Lỗi khi hỏi nhãn ({type(e).__name__}: {e}). Bỏ qua bài này.", delete_after=10.0)
 
    if currentMessage is not None:
        try:
            await currentMessage.delete()
        except Exception:
            pass
 
    for message, _ in poll_messages.values():
        try:
            if message.poll:
                await message.end_poll()
            await message.delete()
        except Exception:
            pass
 
    print("Chuẩn bị reset")
    await reset(None)
 
 
def answer_to_label(poll_message, page, answer_id):
    poll = poll_message.poll
    if poll is not None:
        for position, answer in enumerate(poll.answers):
            if answer.id == answer_id and position < len(page):
                return page[position]
    return page[answer_id - 1]
 
 
async def reset(message):
    print("đã reset")
    global x_input, y_predict,y_answer,temp_array_question
    x_input= ""       # path ảnh hiện tại
    y_predict= []     # nhãn model dự đoán
    y_answer= []  
    if message is not None:
        try:
            if message.poll:
                await message.end_poll()
            await message.delete()
        except Exception:
            pass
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
 
 
