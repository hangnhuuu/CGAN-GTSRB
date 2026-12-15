# CGAN-GTSRB

## 1. Giới thiệu đề tài

**Ứng dụng mô hình mạng đối kháng có điều kiện (cGAN) trong bài toán sinh ảnh biển báo giao thông theo nhãn lớp chỉ định.**

- Học phần: Học sâu (Deep Learning).
- Ngành: Trí tuệ nhân tạo.
- Khoa: Công nghệ thông tin.
- Trường: Đại học Quy Nhơn.

Đề tài ứng dụng mạng đối kháng có điều kiện (Conditional Generative Adversarial Network – cGAN) để sinh ảnh biển báo giao thông theo nhãn lớp được chỉ định trên bộ dữ liệu GTSRB.

## 2. Mục tiêu đề tài

- Khảo sát, lựa chọn và tiền xử lý dữ liệu biển báo giao thông.
- Xây dựng và huấn luyện mô hình cGAN.
- Sinh ảnh biển báo giao thông theo nhãn lớp chỉ định.
- Đánh giá chất lượng, độ đa dạng và mức độ phù hợp nhãn của ảnh sinh.
- Sử dụng CNN độc lập để hỗ trợ đánh giá định lượng.
- Khảo sát ảnh hưởng của hàm mất mát Least Squares thông qua thực nghiệm bổ sung Conditional LSGAN.

## 3. Bộ dữ liệu

Đề tài sử dụng bộ dữ liệu German Traffic Sign Recognition Benchmark (GTSRB), lựa chọn 5 lớp biển báo giao thông.

| Nhãn gốc | Nhãn ánh xạ | Loại biển báo | Huấn luyện | Kiểm thử |
|---:|---:|---|---:|---:|
| 1 | 0 | Giới hạn tốc độ 30 km/h | 1.500 | 720 |
| 2 | 1 | Giới hạn tốc độ 50 km/h | 1.500 | 750 |
| 12 | 2 | Đường ưu tiên | 1.410 | 690 |
| 13 | 3 | Nhường đường | 1.440 | 720 |
| 38 | 4 | Đi về phía bên phải | 1.380 | 690 |
| | | **Tổng cộng** | **7.230** | **3.570** |

### Tiền xử lý dữ liệu

- Chuyển ảnh sang không gian màu RGB.
- Thay đổi kích thước ảnh về 64 × 64 pixel.
- Chuẩn hóa giá trị pixel về khoảng [-1, 1].
- Ánh xạ nhãn gốc về các giá trị từ 0 đến 4.
- Kiểm tra tính hợp lệ của ảnh và nhãn.

## 4. Phương pháp thực hiện

### 4.1. Mô hình chính – Conditional DCGAN

Mô hình gồm hai mạng neural được huấn luyện đối kháng:

**Generator (G):**

- Nhận vector nhiễu ngẫu nhiên và nhãn lớp chỉ định.
- Biểu diễn nhãn bằng Embedding.
- Sử dụng Transposed Convolution, Batch Normalization và ReLU.
- Sử dụng hàm kích hoạt Tanh ở lớp đầu ra.
- Sinh ảnh RGB có kích thước 64 × 64 pixel.

**Discriminator (D):**

- Nhận ảnh và thông tin nhãn điều kiện.
- Biểu diễn nhãn bằng One-hot Encoding.
- Sử dụng Convolution, Batch Normalization và LeakyReLU.
- Phân biệt ảnh thật và ảnh sinh dựa trên nhãn điều kiện.

### 4.2. Cấu hình huấn luyện

| Thông số | Giá trị |
|---|---|
| Kích thước ảnh | 64 × 64 × 3 |
| Số lớp | 5 |
| Số chiều vector nhiễu | 100 |
| Số chiều Embedding | 50 |
| Batch size | 64 |
| Số epoch | 50 |
| Learning rate | 0.0002 |
| Optimizer | Adam |
| Beta 1 | 0.5 |
| Beta 2 | 0.999 |
| Hàm mất mát | BCEWithLogitsLoss |
| Random seed | 42 |

### 4.3. Đánh giá bằng CNN độc lập

CNN được huấn luyện trên ảnh biển báo thật và kiểm thử trên tập dữ liệu kiểm thử nhằm hỗ trợ đánh giá mức độ phù hợp giữa ảnh sinh và nhãn điều kiện.

CNN chỉ đóng vai trò công cụ đánh giá, không tham gia vào quá trình huấn luyện cGAN.

### 4.4. Thực nghiệm bổ sung – Conditional LSGAN

Conditional LSGAN giữ nguyên kiến trúc mạng đối kháng có điều kiện và sử dụng hàm mất mát bình phương thay cho hàm mất mát BCE nhằm khảo sát ảnh hưởng của việc thay đổi hàm mục tiêu huấn luyện.

Đây là thực nghiệm bổ sung, không thay thế mô hình cGAN chính của đề tài.

## 5. Công nghệ sử dụng

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- OpenCV
- Scikit-learn
- Google Colab
- Google Drive
- GitHub

## 6. Cấu trúc mã nguồn

| Notebook | Nội dung |
|---|---|
| `01_Khao_sat_du_lieu_GTSRB.ipynb` | Tải, khảo sát, lựa chọn và tiền xử lý dữ liệu GTSRB |
| `02_Huan_luyen_va_danh_gia_cGAN.ipynb` | Xây dựng, huấn luyện, sinh ảnh và đánh giá mô hình cGAN |
| `03_Danh_gia_CNN_doc_lap.ipynb` | Xây dựng CNN độc lập và đánh giá mức độ phù hợp nhãn của ảnh sinh |
| `04_Huan_luyen_va_danh_gia_LSGAN.ipynb` | Thực nghiệm bổ sung với Conditional LSGAN |

## 7. Hướng dẫn thực hiện

### Chuẩn bị môi trường

- Sử dụng Google Colab.
- Kết nối Google Drive để lưu dữ liệu, mô hình, checkpoint và kết quả.
- Sử dụng GPU để hỗ trợ quá trình huấn luyện.
- Kiểm tra và điều chỉnh đường dẫn thư mục dự án phù hợp với tài khoản Google Drive đang sử dụng.

### Thứ tự thực hiện

1. Chạy Notebook 01 để khảo sát và chuẩn bị dữ liệu.
2. Chạy Notebook 02 để xây dựng, huấn luyện và đánh giá cGAN.
3. Chạy Notebook 03 để đánh giá ảnh sinh bằng CNN độc lập.
4. Chạy Notebook 04 để thực hiện thí nghiệm bổ sung Conditional LSGAN.

Các notebook sau sử dụng cấu hình, mô hình hoặc kết quả được lưu từ các notebook trước.

Bộ dữ liệu, trọng số mô hình và checkpoint không được lưu trực tiếp trong repository này.

## 8. Kết quả thực nghiệm

### 8.1. Mô hình cGAN

- Huấn luyện trên 7.230 ảnh thuộc 5 lớp biển báo.
- Hoàn thành 50 epoch huấn luyện.
- Sinh ảnh biển báo theo nhãn lớp chỉ định.
- Theo dõi hàm mất mát của Generator và Discriminator.
- Phân tích chất lượng, độ đa dạng và mức độ phù hợp nhãn của ảnh sinh.

### 8.2. Kết quả CNN độc lập

| Chỉ số | Kết quả |
|---|---:|
| Số ảnh kiểm thử thật | 3.570 |
| Accuracy trên ảnh thật | 98,29% |
| Số ảnh sinh cGAN được đánh giá | 5.000 |
| Số ảnh có nhãn dự đoán phù hợp | 4.771 |
| Tỷ lệ phù hợp nhãn theo CNN | 95,42% |

### 8.3. Kết quả theo từng lớp

| Loại biển báo | Tỷ lệ phù hợp nhãn theo CNN |
|---|---:|
| Giới hạn tốc độ 30 km/h | 99,60% |
| Giới hạn tốc độ 50 km/h | 81,10% |
| Đường ưu tiên | 99,70% |
| Nhường đường | 99,60% |
| Đi về phía bên phải | 97,10% |
| **Tổng thể** | **95,42%** |

### 8.4. Thực nghiệm bổ sung Conditional LSGAN

| Chỉ số | Conditional DCGAN | Conditional LSGAN |
|---|---:|---:|
| Số epoch | 50 | 50 |
| Số ảnh sinh được đánh giá | 5.000 | 5.000 |
| Số ảnh phù hợp nhãn theo CNN | 4.771 | 4.752 |
| Tỷ lệ phù hợp nhãn theo CNN | 95,42% | 95,04% |

Trong điều kiện thực nghiệm hiện tại, Conditional LSGAN chưa cải thiện tỷ lệ phù hợp nhãn tổng thể so với mô hình chính.

Kết quả đánh giá bằng CNN là chỉ số hỗ trợ, không đại diện cho độ chính xác tuyệt đối về ngữ nghĩa hoặc chất lượng thị giác của ảnh sinh.

## 9. Hạn chế

- Chất lượng ảnh sinh chưa đồng đều giữa các lớp.
- Một số ảnh có độ sáng thấp hoặc biểu tượng chưa rõ ràng.
- Hai lớp giới hạn tốc độ 30 km/h và 50 km/h còn xảy ra hiện tượng nhầm lẫn.
- Phạm vi thực nghiệm giới hạn ở 5 lớp biển báo.
- Kết quả đánh giá phụ thuộc một phần vào khả năng phân loại của CNN độc lập.
- Chưa thực nghiệm trên nhiều seed huấn luyện để đánh giá độ ổn định giữa các lần chạy.

## 10. Hướng phát triển

- Mở rộng số lượng lớp biển báo giao thông.
- Cải thiện độ rõ nét của biểu tượng và chữ số.
- Nâng cao chất lượng và độ ổn định của ảnh sinh.
- Khảo sát khả năng ứng dụng mô hình trên dữ liệu biển báo giao thông Việt Nam.

## 11. Kết luận

Đề tài xây dựng và thực nghiệm mô hình mạng đối kháng có điều kiện trong bài toán sinh ảnh biển báo giao thông theo nhãn lớp chỉ định trên bộ dữ liệu GTSRB.

Kết quả cho thấy mô hình có khả năng sinh ảnh theo thông tin điều kiện, đồng thời vẫn tồn tại những hạn chế về chất lượng thị giác và khả năng phân biệt một số lớp biển báo.

Đây là cơ sở để tìm hiểu, đánh giá và tiếp tục phát triển các phương pháp sinh ảnh có điều kiện trong lĩnh vực Học sâu.
