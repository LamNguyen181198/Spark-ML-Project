# Spark Sentiment Analysis (Sentiment140)

Project này xây pipeline phân loại cảm xúc tweet (negative/positive) bằng Spark MLlib:
- Tiền xử lý dữ liệu Sentiment140 bằng pandas.
- Huấn luyện mô hình Spark Pipeline (Tokenizer + N-gram + TF-IDF + Logistic Regression).
- Suy luận streaming từ Kafka bằng Structured Streaming.

## 1) Cấu trúc project

```text
Spark ML Project/
├─ pull_sample_twitter_data.py
├─ preprocess.py
├─ text_clean.py
├─ train_and_test.ipynb
├─ streaming_predict.py
├─ ingest_social_to_kafka.py
├─ Dockerfile
├─ requirements.txt
├─ sentiment140/
├─ cleaned_data/
└─ trained_model/
```

## 2) Yêu cầu hệ thống

- Python 3.11
- Java (khuyến nghị JDK 17)
- Apache Spark 3.5.x
- Kafka (nếu chạy luồng streaming)
- Windows: cần cấu hình Hadoop local + `winutils.exe` để Spark ghi model local ổn định

## 3) Cài đặt môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4) Lấy dữ liệu Sentiment140

### Cách A: dùng script tải từ Kaggle

```powershell
python pull_sample_twitter_data.py
```

Script sẽ tải về thư mục tương tự `sentiment140/...`.

### Cách B: tự đặt file vào đúng path

Đảm bảo file gốc nằm đúng đường dẫn:

```text
./sentiment140/versions/2/training.1600000.processed.noemoticon.csv
```

## 5) Tiền xử lý dữ liệu

```powershell
python preprocess.py
```

Kết quả tạo file:

```text
./cleaned_data/training_cleaned.csv
```

### Logic clean chính

Được gom trong `text_clean.py` và tái sử dụng ở cả train + streaming để tránh lệch phân phối dữ liệu:
- URL -> `URL`
- Email -> `EMAIL`
- Mention -> `USER`
- Emoticon -> `EMOTICON`
- Bỏ ký tự đặc biệt, chuẩn hóa khoảng trắng
- Lowercase, rút gọn ký tự lặp

## 6) Huấn luyện mô hình (Notebook)

Mở `train_and_test.ipynb`, chạy tuần tự từ trên xuống.

Notebook sẽ:
- Load dữ liệu cleaned
- Chia train/test
- Train Spark Pipeline:
  - `Tokenizer`
  - `NGram(n=2)`
  - 2 nhánh `CountVectorizer + IDF` cho unigram/bigram
  - `VectorAssembler`
  - `LogisticRegression`
- Đánh giá bằng Accuracy, F1, AUC
- Vẽ confusion matrix, ROC, top n-grams
- Lưu model vào `./trained_model/spark_pipeline`

## 7) Cấu hình Hadoop trên Windows (rất quan trọng)

Nếu gặp lỗi khi save model kiểu:
- `HADOOP_HOME and hadoop.home.dir are unset`
- `Could not locate Hadoop executable: C:\hadoop\bin\winutils.exe`

Làm như sau:

1. Tạo thư mục:

```text
C:\hadoop\bin
```

2. Đặt `winutils.exe` vào:

```text
C:\hadoop\bin\winutils.exe
```

3. Set biến môi trường User:

```powershell
[Environment]::SetEnvironmentVariable('HADOOP_HOME', 'C:\hadoop', 'User')
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (-not (($userPath -split ';') -contains 'C:\hadoop\bin')) {
  [Environment]::SetEnvironmentVariable('Path', 'C:\hadoop\bin;' + $userPath, 'User')
}
```

4. Restart VS Code/Jupyter kernel, chạy lại cell khởi tạo Spark rồi cell save model.

Lưu ý: package `winutils` trong pip KHÔNG thay thế được `winutils.exe` của Hadoop.

## 8) Chạy streaming dự đoán từ Kafka

Sau khi đã có model tại `./trained_model/spark_pipeline`, chạy:

```powershell
python streaming_predict.py
```

Config có thể chỉnh bằng biến môi trường hoặc sửa trực tiếp trong `streaming_predict.py`:
- `KAFKA_BOOTSTRAP_SERVERS` (mặc định `localhost:9092`)
- `KAFKA_INPUT_TOPIC` (mặc định `tweets`)
- `KAFKA_OUTPUT_TOPIC` (mặc định `tweet_sentiment`, đặt rỗng để tắt publish output)
- `CHECKPOINT_DIR`
- `MODEL_PATH`

Input Kafka hỗ trợ 2 dạng:
- Plain text: `hello world`
- JSON: `{"text":"I love this movie"}`

Output gồm:
- `source`
- `cleaned_text`
- `model_label` (0/1 từ model gốc)
- `sentiment` (`negative` / `uncertain` / `positive`)
- `positive_confidence`

Bạn có thể chỉnh ngưỡng để giảm case đoán sai do confidence thấp:

```powershell
$env:POSITIVE_THRESHOLD="0.70"
$env:NEGATIVE_THRESHOLD="0.30"
python streaming_predict.py
```

`uncertain` nghĩa là model chưa đủ chắc, nằm giữa 2 ngưỡng trên.

### Khởi động Kafka local trước khi chạy stream

Nếu bạn gặp log kiểu `Connection to node -1 (localhost:9092) could not be established`,
thì Kafka broker chưa chạy ở `localhost:9092`.

Kiểm tra nhanh port 9092:

```powershell
netstat -ano | findstr :9092
```

Nếu không có dòng nào, hãy start Kafka trước (ví dụ với Docker):

```powershell
docker run -d --name kafka -p 9092:9092 apache/kafka:latest
```

Tạo topic input/output (nếu broker không auto-create):

```powershell
docker exec kafka /opt/kafka/bin/kafka-topics.sh --create --if-not-exists --topic tweets --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1
docker exec kafka /opt/kafka/bin/kafka-topics.sh --create --if-not-exists --topic tweet_sentiment --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1
```

Gửi thử một message vào topic `tweets`:

```powershell
docker exec -it kafka /opt/kafka/bin/kafka-console-producer.sh --topic tweets --bootstrap-server localhost:9092
```

Nhập một dòng ví dụ:

```text
{"text":"I love this movie"}
```

### Chạy app bằng Docker

Build image cho app:

```powershell
docker build -t spark-sentiment-app .
```

Chạy app container và kết nối tới Kafka đang chạy trên host:

```powershell
docker run --rm -it `
  -e KAFKA_BOOTSTRAP_SERVERS=host.docker.internal:9092 `
  -e KAFKA_INPUT_TOPIC=tweets `
  -e KAFKA_OUTPUT_TOPIC=tweet_sentiment `
  -e MODEL_PATH=/app/trained_model/spark_pipeline `
  -v ${PWD}/trained_model:/app/trained_model `
  -v ${PWD}/checkpoints:/app/checkpoints `
  spark-sentiment-app
```

Ghi chú:
- Trước khi chạy Docker app, phải có model tại `trained_model/spark_pipeline`.
- Trên Docker Desktop for Windows/Mac, dùng `host.docker.internal:9092` để container truy cập Kafka trên máy host.

## 9) Gợi ý run nhanh end-to-end

```powershell
python preprocess.py
# Mở notebook train_and_test.ipynb, chạy toàn bộ cell để tạo model
python streaming_predict.py
```

## 10) Đẩy dữ liệu social thật vào Kafka để test sentiment

Script `ingest_social_to_kafka.py` sẽ pull post theo query rồi đẩy vào topic `tweets`.

Chạy app stream trước ở terminal A:

```powershell
python streaming_predict.py
```

Sau đó bơm data từ nguồn social ở terminal B (hiện tại chỉ hỗ trợ Bluesky):

### 10.1 Bluesky (không cần API key)

```powershell
python ingest_social_to_kafka.py --source bluesky --query "bitcoin" --limit 20
```

Mặc định script sẽ:
- Chỉ lấy bài tiếng Anh (`--english-only`)
- Loại bài có dấu hiệu video/quảng cáo (`--exclude-video-ads`)

Nếu muốn tắt các bộ lọc này:

```powershell
python ingest_social_to_kafka.py --source bluesky --query "bitcoin" --limit 20 --no-english-only --no-exclude-video-ads
```

### 10.2 Xem output sentiment từ Kafka

```powershell
docker exec -i kafka /opt/kafka/bin/kafka-console-consumer.sh --topic tweet_sentiment --bootstrap-server localhost:9092 --from-beginning --max-messages 20
```

Ví dụ truyền source/topic khác:

```powershell
python ingest_social_to_kafka.py --source bluesky --query "nvidia" --limit 30 --topic tweets --bootstrap localhost:9092
```

## 11) Troubleshooting nhanh

- `Permission denied` khi pip install: dùng venv hoặc `--user`.
- Spark save model lỗi Hadoop trên Windows: kiểm tra lại `C:\hadoop\bin\winutils.exe`.
- Không đọc được Kafka: kiểm tra broker `localhost:9092` có đang chạy không và topic có tồn tại không.
- Cảnh báo `AdminClientConfig ... were supplied but are not used yet`: cảnh báo thông tin, có thể bỏ qua; vấn đề chính vẫn là broker chưa reachable.
- Nếu gặp lỗi Arrow `sun.misc.Unsafe or java.nio.DirectByteBuffer...`: phiên bản hiện tại của `streaming_predict.py` đã tắt Arrow cho Spark và dùng UDF thường để tránh lỗi này trên Windows/JDK mới.
