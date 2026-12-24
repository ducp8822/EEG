Model Architecture Contract

File này mô tả cách một model mới được nạp vào pipeline, input mà model nhận và output mà model phải trả về.

1. Model discovery

Tên file model phải trùng với MODEL_NAME.

Ví dụ:

models/
├── __init__.py
├── maet.py
└── rit.py

Nếu chạy:

python run.py --model rit

thì pipeline sẽ tự nạp:

models/rit.py

Mỗi file model phải expose hàm:

def build_model(cfg):
    return YourModel(cfg)

Bên trong file có thể có bao nhiêu block/class tùy ý.

Ví dụ:

class EEGEncoder(nn.Module):
    ...

class EyeEncoder(nn.Module):
    ...

class FusionBlock(nn.Module):
    ...

class MyModel(nn.Module):
    ...

def build_model(cfg):
    return MyModel(cfg)

Pipeline bắt buộc `build_model(cfg)` và tự động phát hiện `build_loss(cfg)` nếu model cung cấp.

Model có thể tùy chọn expose thêm:

def build_loss(cfg):
    return YourLoss(cfg)

Nếu có `build_loss`, trainer sẽ dùng loss do file model cung cấp thay cho loss mặc định.
Loss nhận:

outputs          # toàn bộ dictionary do model.forward() trả về
batch            # batch đầy đủ đã được chuyển lên device
class_weights    # Tensor hoặc None

Loss có thể trả về một trong ba dạng:

loss

(loss, {"ce": ce_loss, "aux": aux_loss})

{"loss": loss, "ce": ce_loss, "aux": aux_loss}

`loss` bắt buộc là scalar Tensor. Các metric bổ sung phải là scalar để trainer log
theo epoch và MLflow. Nên dùng `nn.Module` nếu loss có parameter học được; loss sẽ
được đăng ký cùng model, chuyển device và lưu trong checkpoint tự động.

2. Input

Model nhận một batch dạng dictionary:

batch["eeg"]   # Tensor shape: [B, 62, 5]
batch["eye"]   # Tensor shape: [B, 33]

Trong đó:

B: batch size

62: số EEG channels/electrodes

5: số feature/frequency bands trên mỗi EEG channel

33: số eye-tracking features

Ví dụ:

def forward(self, batch):
    eeg = batch["eeg"]   # [B, 62, 5]
    eye = batch["eye"]   # [B, 33]

Model có toàn quyền quyết định cách sử dụng input:

chỉ dùng EEG;

chỉ dùng Eye;

dùng cả EEG và Eye;

flatten EEG;

xử lý theo channel;

xử lý theo frequency band;

dùng CNN, Transformer, GNN, Mamba, MLP hoặc kiến trúc khác;

fusion EEG và Eye ở bất kỳ tầng nào.

3. Output bắt buộc

forward() phải trả về một dictionary có key:

{
    "logits": logits
}

logits phải có shape:

[B, 7]

Trong đó 7 là số class cảm xúc.

Ví dụ tối thiểu:

class MyModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        ...

    def forward(self, batch):
        eeg = batch["eeg"]
        eye = batch["eye"]

        ...

        logits = ...

        return {
            "logits": logits
        }


def build_model(cfg):
    return MyModel(cfg)

Trainer và evaluator sẽ dùng:

outputs = model(batch)
logits = outputs["logits"]

4. Output bổ sung

Model có thể trả thêm các tensor khác nếu cần:

return {
    "logits": logits,
    "embedding": embedding,
    "attention": attention_weights,
}

Nhưng output bắt buộc duy nhất để pipeline train/evaluate hoạt động là:

outputs["logits"]

Custom loss có thể đọc bất kỳ output bổ sung nào, ví dụ `eeg_logits`,
`eye_logits`, `domain_logits`, `intensity_pred`, `projection` hoặc attention map.

Tóm tắt

MODEL_NAME
    │
    ▼
models/<MODEL_NAME>.py
    │
    ▼
build_model(cfg)
    │
    ▼
nn.Module
    │
    ├── input EEG : [B, 62, 5]
    ├── input Eye : [B, 33]
    │
    ▼
YOUR ARCHITECTURE
    │
    ▼
{
    "logits": Tensor[B, 7]
}
