# Nguyễn Văn Minh (2A202604117) · Lab N20

## 1. Bài toán và dữ liệu

Nhận dạng một chữ số viết tay đã được cắt riêng, thuộc một trong 10 lớp (0–9). Ví dụ sử dụng: nhân viên số hoá biểu mẫu, với lỗi đọc sai mã nguy hiểm hơn việc phải kiểm tra thủ công vì mã sai vẫn có thể trông hợp lệ. Metric chính là **accuracy**; metric phụ là **macro-F1** để mỗi chữ số có trọng số như nhau.

Dùng [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) của E. Alpaydin và C. Kaynak (UCI, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Giữ các tập gốc trong `optdigits-orig`: **1.934 train** (`tra`), **946 val** (`cv`), **1.797 test** (`windep`); không dùng `wdep` (943 ảnh). Theo tài liệu UCI, tập test gồm 13 người viết khác nhóm 30 người viết cung cấp dữ liệu phát triển. Không có mã người viết ở từng ảnh để tự xác minh train và val có tách theo người hay không. Script kiểm tra không có đầu vào trùng hệt giữa các tập ở cả 32×32 và 8×8; kiểm tra trùng với test chỉ diễn ra ở bước cuối.

## 2. Baseline

MLP `64 → 128 (ReLU) → 10`, khởi tạo ngẫu nhiên, không dùng pretrained. Mỗi ảnh nhị phân 32×32 được lấy trung bình theo ô 4×4 thành 64 giá trị trong [0, 1]. Train 20 epoch, batch 64, cross-entropy, SGD không momentum, không augmentation, không weight decay. **LR thực tế là 0.08 ở cả 20 epoch** (`lr` trong `results.csv`). Chạy trên một luồng CPU Intel Core i7-6920HQ; `base_s0` mất 1.59 giây (~0.026 phút), gồm đọc train/val, huấn luyện và đánh giá từng epoch, không gồm khởi động Python. Checkpoint epoch 20 đạt **95.88% accuracy** và **95.85% macro-F1** trên val.

```bash
python tools/digits_lab.py train base 0
```

## 3. Chẩn đoán

![Cross-entropy và accuracy của baseline seed 0](figures/baseline_curves.png)

Val loss giảm từ 2.062 (epoch 1) còn 0.298 (epoch 10) rồi 0.172 (epoch 20); train loss cuối là 0.178. Hai đường loss bám sát nhau, nên không thấy dấu hiệu overfit rõ ở baseline. Accuracy dao động nhẹ ở cuối (95.77% → 95.14% ở epoch 16–17, rồi lên 95.88% ở epoch 20). Loss còn giảm ở cuối ngân sách: chưa có bằng chứng baseline đã hội tụ, cũng chưa đủ để kết luận LR quá cao.

![Ba lỗi val của baseline; hàng dưới là đầu vào 8×8](figures/baseline_errors.png)

Trong 39 ảnh sai, `3 → 9` xảy ra 4 lần, `4 → 8` 3 lần và `9 → 4` 2 lần. Ở ảnh #143, nét phía trên của số 3 nhập thành một khối sáng sau pooling; ảnh #690 có phần trên hở của số 4 và nét dưới chéo; ảnh #22 có vòng nghiêng và đuôi dài. Những nét này cho thấy giới hạn có thể đến từ biểu diễn 8×8 và kiểu viết, nhưng ảnh lỗi không chứng minh vị trí là nguyên nhân.

- **Momentum:** nếu SGD chưa tiến đủ xa trong 20 epoch, tích luỹ gradient theo hướng nhất quán có thể hạ loss sớm và tăng accuracy val.
- **Cosine:** nếu bước cập nhật cố định gây dao động cuối kỳ, giảm LR dần có thể làm val ổn định hơn mà không mất accuracy.
- **Dịch ảnh:** nếu chữ số nhạy với vị trí nét so với lưới pooling, dịch ảnh nhẹ lúc train có thể tăng accuracy trên val không dịch.

## 4. Thí nghiệm

Giữ nguyên split, mô hình, 20 epoch, batch 64, loss và LR đầu 0.08. Các run cùng seed có cùng trọng số khởi tạo và thứ tự minibatch; biến đổi ảnh dùng bộ sinh ngẫu nhiên riêng. Tất cả đều lấy checkpoint có accuracy val cao nhất; nếu bằng nhau thì dùng macro-F1, nếu vẫn bằng thì giữ epoch sớm hơn. Thời gian tính bằng phút wall-clock trên CPU (không dùng GPU). Lệnh mỗi dòng có dạng `python tools/digits_lab.py train <cấu_hình> <seed>`.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Accuracy val (%) | Macro-F1 val (%) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | Mốc sàng lọc | 95.88 | 95.85 | 0.026 | Checkpoint epoch 20 |
| momentum_s0 | Momentum SGD 0 → 0.9 | Hội tụ nhanh hơn | 97.46 | 97.45 | 0.026 | +1.59 điểm % accuracy; chọn xác nhận |
| cosine_s0 | LR cố định → cosine, `T_max=20` | Bớt dao động cuối kỳ | 94.71 | 94.72 | 0.026 | −1.16 điểm % accuracy |
| translate_s0 | Dịch x/y ngẫu nhiên ±2 px trên ảnh train 32×32, trước pooling | Bớt nhạy vị trí nét | 95.67 | 95.66 | 0.031 | −0.21 điểm % accuracy |
| base_s1 | — | Mốc ghép cặp | 95.67 | 95.64 | 0.025 | Checkpoint epoch 19 |
| momentum_s1 | Momentum 0.9 | Xác nhận trên seed mới | 97.15 | 97.12 | 0.026 | Tăng cả hai metric |
| base_s2 | — | Mốc ghép cặp | 95.88 | 95.84 | 0.027 | Checkpoint epoch 20 |
| momentum_s2 | Momentum 0.9 | Xác nhận trên seed mới | 97.46 | 97.40 | 0.028 | Tăng cả hai metric |
| base_s3 | — | Mốc ghép cặp | 95.77 | 95.74 | 0.028 | Checkpoint epoch 19 |
| momentum_s3 | Momentum 0.9 | Xác nhận trên seed mới | 97.46 | 97.40 | 0.027 | Tăng cả hai metric |

Momentum qua 96% accuracy val ở epoch 4 và đạt loss 0.091 ở checkpoint epoch 11, phù hợp với giả thuyết học nhanh hơn trong cùng ngân sách. Cosine chỉ dùng LR khoảng 0.00049 ở epoch cuối; đường accuracy phẳng hơn nhưng val loss cuối vẫn 0.281 so với 0.172 của baseline, phù hợp với khả năng LR giảm trước khi mô hình học xong. Dịch ảnh thay đổi vị trí nét nhưng không khôi phục chi tiết mất khi pooling, và ảnh gốc đã được căn giữa. Kết quả một seed không đủ để kết luận cosine hoặc dịch ảnh luôn kém hơn.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: momentum

Sàng lọc ba kỹ thuật trên seed 0, chốt kỹ thuật theo accuracy val (hoà thì dùng macro-F1), sau đó chạy cặp xác nhận ở seed 1–3. Seed của checkpoint cuối cố định là 0, không chọn lại seed có điểm cao nhất. Quyết định được ghi trong [`runs/selection.json`](runs/selection.json) trước khi chạy các seed xác nhận và trước khi mở test.

| Seed | Δ accuracy (điểm %) | Δ macro-F1 (điểm %) |
|---|---:|---:|
| 0 (sàng lọc) | +1.59 | +1.60 |
| 1 | +1.48 | +1.48 |
| 2 | +1.59 | +1.56 |
| 3 | +1.69 | +1.66 |
| Trung bình 4 cặp | +1.59 | +1.58 |
| Min–max 4 cặp | [+1.48, +1.69] | [+1.48, +1.66] |

Nguồn: [`compare` accuracy](runs/compare_base_vs_momentum_val_acc.json) và [`compare` macro-F1](runs/compare_base_vs_momentum_val_macro_f1.json). Ba seed xác nhận đều cùng chiều với seed sàng lọc, và macro-F1 không giảm để đổi lấy accuracy. Min–max không cắt 0 nhưng không phải khoảng tin cậy. `compare.py` cho sign-flip p = 0.125 ở cả hai metric (mức nhỏ nhất với 4 cặp); seed 0 đã dùng để sàng lọc và cả 4 cặp dùng chung một tập val. Đây là bằng chứng về tính ổn định qua seed trên split này, không phải bằng chứng rằng momentum sẽ cải thiện cùng mức ở người viết mới.

Kiểm tra thêm tại **cùng epoch 20**, không chọn checkpoint tốt nhất của từng run: từ cột `val_acc` trong `results.csv`, momentum tăng lần lượt **+1.37, +1.69, +0.74 và +1.06 điểm %** ở seed 0–3, trung bình **+1.22 điểm %** (min–max **[+0.74, +1.69]**). Mức tăng nhỏ hơn khi lấy checkpoint tốt nhất của mỗi run, nhưng vẫn cùng chiều ở cả bốn cặp. Kiểm tra này chỉ dùng log val đã có và không thay đổi checkpoint cuối.

## 6. Ngưỡng

Dùng `argmax` trên 10 logits: mỗi ảnh thuộc đúng một lớp, và thí nghiệm không có phương án từ chối dự đoán. Không chọn ngưỡng confidence trên val hay test. Nếu dùng cho nhập mã thực tế, nên thêm luồng kiểm tra thủ công cho mẫu không chắc chắn; cần tập val phù hợp để hiệu chỉnh trước khi triển khai.

## 7. Test (một lần)

Chỉ đánh giá `momentum_s0` (epoch 11, `argmax`), **1 lần** theo [`runs/TEST_LOG.txt`](runs/TEST_LOG.txt) (UTC). Trên 1.797 ảnh của nhóm người viết chưa thấy trong quá trình phát triển: **94.32% accuracy** (1.695/1.797), **94.34% macro-F1**, loss **0.1748**, từ [`eval_test.json`](runs/momentum_s0/eval_test.json). Accuracy thấp hơn val của cùng checkpoint khoảng 3.14 điểm %, phù hợp với việc test có nhóm người viết khác và checkpoint được chọn trên val. Phép đo này không tách được hai nguyên nhân đó; vì không đo baseline trên test nên không kết luận mức tăng do momentum trên test.

## 8. Hạn chế và bước tiếp

Bốn seed chỉ thay đổi khởi tạo và thứ tự dữ liệu, không thay đổi nhóm người viết; cosine và dịch ảnh chỉ được sàng lọc trên một seed. Ảnh UCI đã được cắt, căn giữa và nhị phân hoá, nên chưa đại diện cho biểu mẫu chụp bằng điện thoại. Nếu có thêm 500 ảnh có nhãn, ưu tiên thu từ người viết và điều kiện chụp mới, lưu mã người viết để chia nhóm không giao nhau. Nếu chỉ có thêm thời gian tính toán, ưu tiên lặp hai kỹ thuật chưa xác nhận và thử input 16×16 với ngân sách epoch cố định; báo cáo thêm lỗi theo lớp và mức giảm lỗi trên nhóm người viết mới.

## 9. Cách chạy lại

Đã chạy bằng Python 3.12.3, PyTorch 2.6.0+cpu, NumPy 1.26.4, Matplotlib 3.8.4, PyYAML 6.0.1 trên Linux/WSL2 x86-64. Dùng Bash, `curl`, GNU `gzip` (để đọc các file `.Z` gốc), và `sha256sum`. Các lệnh chạy trên bản sao tạm để không ghi đè log nộp bài. Số đo thời gian có thể khác theo máy.

```bash
set -e
scratch=$(mktemp -d)
cp -r tools "$scratch/"
cp REPORT.md verify.py "$scratch/"
cd "$scratch"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.6.0+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 matplotlib==3.8.4 pyyaml==6.0.1
export MPLBACKEND=Agg
mkdir data
curl -fL 'https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip' -o data/optdigits.zip
printf '%s\n' '0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0  data/optdigits.zip' | sha256sum -c -

python tools/digits_lab.py train base 0
python tools/digits_lab.py diagnose
for technique in momentum cosine translate; do
  python tools/digits_lab.py train "$technique" 0
done
winner=$(python tools/digits_lab.py select)
for seed in 1 2 3; do
  python tools/digits_lab.py train base "$seed"
  python tools/digits_lab.py train "$winner" "$seed"
done
for metric in acc macro_f1; do
  python tools/compare.py --a 'runs/base_s*' --b "runs/${winner}_s*" --metric "$metric"
done
# Chỉ cần lệnh test này nếu muốn tái lập toàn bộ hồ sơ trong thư mục tạm.
python tools/digits_lab.py test
python verify.py
```
