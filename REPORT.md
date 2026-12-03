# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho `baseline`, `round0`, `round1`, `round2`, cấu hình chuẩn 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp (`car`, `truck`, `pedestrian`):**
  - Tổng cộng **30 ảnh** cố định từ 3 đoạn ghi (`R04`: 10 ảnh, `R05`: 10 ảnh, `R06`: 10 ảnh; trong đó có 3 ảnh 0 box đạt ngưỡng là `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`).
  - Số box ground truth: **`car`: 71**, **`truck`: 6**, **`pedestrian`: 1** (tổng **78 box**).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:**
  - Dùng lệnh `python tools/al.py init --seed 42` để lấy mẫu phân tầng đều qua tất cả 7 đoạn ghi trong `pool` (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đảm bảo mọi cặp ảnh trong cùng đoạn ghi cách nhau ít nhất 3 giây.
  - **Lý do:** Giữ nguyên tập 20 ảnh phân bổ đều theo đoạn ghi giúp mô hình vòng 0 tiếp xúc với nhiều điều kiện ánh sáng, bối cảnh đường phố và góc nhìn khác nhau ngay từ tập hạt giống ban đầu, tránh bị lệch vào một đoạn ghi duy nhất trước khi bước vào vòng chọn ảnh theo độ bất định.
  - Kết quả gán nhãn vòng 0 (20 ảnh): **`car`: 27**, **`truck`: 3**, **`pedestrian`: 1** (có 4 ảnh không chứa vật đạt ngưỡng: `d19_039.jpg`, `d19_155.jpg`, `d19_195.jpg`, `d19_278.jpg`).
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Áp dụng nhất quán [GUIDELINE.md](docs/GUIDELINE.md) cho cả test và mọi vòng train: giữ chặt ngưỡng chiều cao box `>= 16 px` (xóa mọi xe xa dưới ngưỡng dù vẫn nhận ra hình dáng lờ mờ, ví dụ xe quá xa giữa đường ở `d19_068.jpg`).
  - Với trường hợp xe bán tải (pickup): thùng thấp tiêu chuẩn (kể cả có thanh giá nhẹ) gán `car`; bán tải gắn thùng/khung chuyên dụng cao hơn cabin hoặc thùng kín chở hàng gán `truck` (ví dụ `d19_037.jpg`).
  - Với rơ-moóc khung lưới che khuất gần hết xe kéo phía trước (đoạn có trailer lưới màu đen ở phía sau xe kéo): không gán rơ-moóc và bỏ luôn xe kéo nếu không nhìn thấy đủ hình dáng để xác định lớp.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.508 | 0.663 | 0.833 | 0.739 | 0.880 | 0.645 | 0.000 |
| round0 | 20 | 0.511 | 0.824 | 0.782 | 0.803 | 0.896 | 0.638 | 0.000 |
| round1 | 35 | 0.594 | 0.800 | 0.923 | 0.857 | 0.911 | 0.872 | 0.000 |
| round2 | 50 | 0.536 | 0.763 | 0.910 | 0.830 | 0.903 | 0.704 | 0.000 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 50 / 1 / 1 / 7 / 3 | `d19_086.jpg` (`uncertainty = 0.8731`, 6 box ở `conf >= 0.05`) và `d19_029.jpg` (`0.7886`): nhiều xe xếp sát nhau ở làn trái và vùng ngược sáng hoàng hôn có bóng đổ dài, xe tải/van trắng bị che một phần phía sau xe con khiến độ tin cậy lớp và vị trí box rơi quanh mức 0.5. |
| round2 | 15 / 15 | 38 / 1 / 0 / 1 / 0 | `d19_012.jpg` (`uncertainty = 0.8782`, 5 box ở `conf >= 0.05`): cảnh chói sáng mạnh kết hợp hàng xe đỗ chồng sát nhau trong bóng cây đậm bên trái, khó tách ranh giới từng xe. Ngoài ra model chọn 2 ảnh 0 box (`d19_048.jpg`, `d19_061.jpg`, điểm `0.5000`) do nghi ngờ có thể đang bỏ sót hoàn toàn. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - So với `baseline` COCO (mAP50 = **0.508**, Precision = **0.663**, Recall = **0.833**, F1 = **0.739**), cả 3 vòng sau khi fine-tune bằng nhãn của tôi đều vượt baseline về **mAP50** và **F1**.
  - Ở **`round0`** (20 ảnh train): Precision tăng mạnh từ **0.663 → 0.824** (+0.161) vì model loại bỏ được nhiều dự đoán thừa của COCO (như 8 FP `pedestrian` và 7 FP `truck` từ `baseline` giảm về 0 và 3), kéo F1 lên **0.803** (+0.064) và `AP50 car` từ **0.880 → 0.896**, dù Recall hơi giảm (0.833 → 0.782) do tập train đầu còn ít đối tượng.
  - Ở **`round1`** (35 ảnh train): đạt hiệu năng cao nhất trên bộ test với **mAP50 = 0.594** (+0.086 so với baseline), **Recall = 0.923** (+0.090), **F1 = 0.857** (+0.118), `AP50 car` đạt **0.911** (+0.031) và `AP50 truck` đạt **0.872** (+0.227). Chất lượng pre-label sinh ra từ `round1` cho `round2` cũng cải thiện rõ rệt: số thao tác phải sửa giảm từ 12 lượt ở vòng 1 (1 chỉnh, 1 đổi lớp, 7 thêm, 3 xóa) xuống chỉ còn 2 lượt ở vòng 2 (1 chỉnh, 1 thêm, 0 đổi lớp, 0 xóa).
  - Ở **`round2`** (50 ảnh train): vẫn cao hơn hẳn `baseline` trên mọi chỉ số tổng hợp (**mAP50 = 0.536** [+0.028], **Precision = 0.763** [+0.100], **Recall = 0.910** [+0.077], **F1 = 0.830** [+0.091], `AP50 car` = **0.903** [+0.023], `AP50 truck` = **0.704** [+0.059]), nhưng giảm so với `round1` chủ yếu do `AP50 truck` giảm từ **0.872 → 0.704**. Nguyên nhân trực tiếp là 15 ảnh vòng 2 bổ sung thêm **39 box `car` nhưng 0 box `truck`** (cùng 2 ảnh trống `d19_048.jpg`, `d19_061.jpg`), làm mất cân bằng lớp trong tập train sâu hơn (118 `car` : 9 `truck` : 3 `pedestrian`) và tăng nhẹ FP `car` (15 → 18) cũng như FP/FN `truck` (từ `tp=5, fp=3, fn=1` thành `tp=4, fp=4, fn=2`).

- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** **`truck`** tăng vượt bậc từ **0.645** (`baseline`) lên **0.872** (+0.227) ở `round1` và kết thúc ở **0.704** (+0.059) ở `round2`; đồng thời **`car`** cải thiện ổn định và giữ mức cao nhất (**0.880 → 0.911 → 0.903**). Lý do là vòng 1 bổ sung đúng 6 mẫu `truck` (tăng gấp 3 tổng số mẫu `truck` từ 3 lên 9) và vòng 1–2 bổ sung 91 mẫu `car` đa dạng góc nhìn/bóng râm, giúp đầu phát hiện thích nghi tốt với quy ước gán nhãn của bài lab hơn trọng số COCO gốc.
  - **Kém nhất:** **`pedestrian`** duy trì **AP50 = 0.000** xuyên suốt cả `baseline` và 3 vòng train (`gt = 1, tp = 0, fn = 1`). Lý do là dữ liệu lớp này cực kỳ khan hiếm ở cả tập train (tổng 50 ảnh chỉ có đúng **3 box `pedestrian`**: 1 ở `round0`, 1 ở `round1`, 1 ở `round2`) lẫn bộ test (chỉ **1 box duy nhất**), và đối tượng test duy nhất lại rất nhỏ/mảnh ở xa nên model không đủ mẫu để học đặc trưng.

- **Lỗi theo ID ảnh (vòng cuối `round2`, đối chiếu `results/round2/test_predictions.csv`, `preview.jpg` và `labels/test.xml`):**
  - **Ví dụ bỏ sót (FN):**
    1. `d19_035.jpg` — bỏ sót nhãn **`pedestrian`** (`xtl=71, ytl=146, xbr=76, ybr=166`, kích thước chỉ 5 × 20 px; không có dự đoán nào ở `conf >= 0.25`). **Giả thuyết:** Người đứng rất xa sát hàng rào trong vùng thiếu sáng và thân hình quá mảnh (bề ngang 5 px), cộng thêm toàn bộ tập train 50 ảnh chỉ có 3 box `pedestrian` nên model hầu như không kích hoạt lớp người ở kích thước nhỏ.
    2. `d19_037.jpg` — bỏ sót nhãn **`truck`** (`xtl=157, ytl=123, xbr=478, ybr=208`, cao 85 px). Model thực tế có phát hiện chiếc xe bán tải lắp khung giá cao này nhưng phân loại nhầm sang **`car`** (`159.1, 126.1, 395.8, 211.6`, `conf = 0.755`, `IoU = 0.689` với GT `truck`). **Giả thuyết:** Cabin xe bán tải nhìn ngang rất giống `car` (đặc biệt khi tập train lệch nặng về `car` với tỉ lệ 118:9 sau vòng 2 không có thêm `truck`), đồng thời phần đuôi có móc rơ-moóc ở mép phải làm box bị co ngắn.
  - **Ví dụ nhận nhầm (FP):**
    1. `d19_184.jpg` — nhận nhầm **`truck`** tại góc mép trái (`0.0, 131.0, 26.2, 177.6`, `conf = 0.506`, thấy rõ ở ô dưới-trái của `results/round2/preview.jpg`). **Giả thuyết:** Đối tượng là phần đầu/thân vuông lớn của một chiếc xe buýt bị cắt ở mép trái (thuộc đối tượng loại bỏ theo Guideline); do hình khối vuông cao giống thùng xe tải và tập train thiếu mẫu negative xe buýt ở mép ảnh nên model nhận nhầm thành `truck`.
    2. `d19_068.jpg` — nhận nhầm **`car`** ở giữa đường (`222.1, 154.6, 239.9, 171.0`, cao 16.4 px, `conf = 0.918`, thấy rõ ở ô trên-phải của `results/round2/preview.jpg`, trong khi ảnh test không có box). **Giả thuyết:** Đây là lỗi biên ngưỡng kích thước **16 px**: xe con chạy xa có chiều cao thực tế mấp mé ngưỡng 16 px (người gán loại vì sát/dưới ngưỡng, còn model dự đoán box lỏng hơn 1–2 px đạt 16.4 px nên vượt bộ lọc `MIN_HEIGHT = 16` và bị tính thành FP có độ tin cậy rất cao).

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - **Phân bố đoạn ghi:** Vòng 0 trải rất đều qua cả 7 đoạn (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh). Ngược lại, active learning tự dồn ngân sách vào các đoạn có nhiều cảnh khó: `round1` tập trung mạnh vào `R07` (6/15 ảnh, nơi có nhiều xe tải và xe che khuất), còn `round2` dồn vào `R03` (4 ảnh), `R01`, `R07`, `R08` (mỗi đoạn 3 ảnh) với nhiều cảnh ngược sáng/bóng cây.
  - **Mật độ và độ khó vật thể:** Ảnh ở vòng 0 thưa vật thể hơn nhiều (trung bình **1.55 box/ảnh** — 31 box/20 ảnh, có 4 ảnh trống). Ảnh do model chọn ở vòng 1 và vòng 2 giàu vật thể và khó hơn hẳn: vòng 1 đạt trung bình **3.93 box/ảnh** (59 box/15 ảnh, 0 ảnh trống, riêng lớp `truck` tăng thêm 6 box), vòng 2 đạt **2.67 box/ảnh** (40 box/15 ảnh) gồm nhiều hàng xe đỗ chồng nhau trong bóng tối (`d19_012.jpg`, `d19_008.jpg`) cộng thêm tối đa 2 ảnh 0 box (`d19_048.jpg`, `d19_061.jpg`) mà model nghi bỏ sót. Tuy nhiên nhược điểm của tiêu chí bất định thuần confidence là có thể chọn lệch về lớp phổ biến (`car` ở vòng 2 có 39 box nhưng 0 `truck`).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - **Phương sai cực lớn ở lớp hiếm:** Bộ test chỉ có đúng **1 box `pedestrian`** và **6 box `truck`** (`R04`, `R05`, `R06`). Với `pedestrian`, chỉ số AP50 gần như mang tính nhị phân (bắt trúng hay trượt 1 vật duy nhất sẽ làm mAP50 dao động ngay ±0.333). Với `truck`, chỉ thay đổi 1 TP/FN và 1 FP giữa `round1` và `round2` đã kéo `AP50 truck` tụt 0.168 điểm (0.872 → 0.704), nên khó kết luận chắc chắn rằng model vòng 2 thực sự kém hơn vòng 1 trên phân bố thực tế rộng hơn.
  - **Độ phủ bối cảnh hẹp và hiệu ứng biên 16 px:** 30 ảnh chỉ đến từ 3 đoạn ghi nên chưa đại diện đủ cho ban đêm, mưa, đường đông người đi bộ hay nhiều loại xe tải khác nhau. Ngoài ra, sai số 1–2 px quanh ngưỡng chiều cao `16 px` (như ở `d19_068.jpg`) có thể tạo ra các FP/FN kỹ thuật làm nhiễu Precision/Recall trên tập test nhỏ.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Điểm dừng:** Tôi dừng ở **`round2`** (tổng 50 ảnh train) và nộp `models/final.pt` từ `round2` theo đúng quy trình chuẩn. Lý do: đã hoàn thành đủ 2 vòng active learning bắt buộc, pre-label vòng 2 đã rất sạch (chỉ cần 2 lượt chỉnh/thêm trên 40 box), đồng thời kết quả `round2` cho thấy nếu tiếp tục chọn thuần theo độ bất định không cân bằng lớp thì hiệu quả biên cho lớp hiếm (`truck`, `pedestrian`) đang chững lại.
  - **Nếu có thêm hai giờ:**
    1. Duyệt tiếp **vòng 3** (từ `selections/round3.txt`) để đánh giá xem khi có 65 ảnh train thì `AP50 truck` có phục hồi trở lại trên 0.85 hay không.
    2. Phân tích thêm `scores.csv` để đánh giá khả năng kết hợp **chọn mẫu ưu tiên lớp hiếm** (tăng trọng số bất định cho các khung hình có dự đoán `truck` hoặc `pedestrian` ở ngưỡng `conf >= 0.05`) nhằm khắc phục sự mất cân bằng 118:9:3 hiện tại.
    3. Trên một nhánh thí nghiệm riêng (không làm thay đổi chuỗi so sánh chuẩn), thử điều chỉnh nhẹ chiến lược huấn luyện (ví dụ giảm `freeze` hoặc tăng `imgsz` để bắt tốt hơn đối tượng nhỏ sát ngưỡng 16 px) và đánh giá chéo trên một tập kiểm định bổ sung để giảm phương sai đo lường.
