# supot-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của vận chuyển tối ưu có giám sát (supervised optimal
transport) giữa các mô hình hỗn hợp Gaussian (GMM), lấy cảm hứng từ abstract
của arXiv:2612.37146 — *Scalable Supervised Optimal Transport of Gaussian
Mixture Models* (Damin Kühn, Michael T. Schaub, nộp 22/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập phương pháp, benchmark hay số
> liệu của tác giả. Nó tự định nghĩa một mô hình nhỏ mà mọi đại lượng đều
> tính exact, để soi cơ chế: metric nền học được, coupling ở mức thành phần,
> và xấp xỉ đường chéo của khoảng cách Bures–Wasserstein.

## Mô hình

- Mỗi thành phần Gaussian có trọng số hữu tỉ, vector trung bình và hiệp
  phương sai **đường chéo** với độ lệch chuẩn hữu tỉ.
- Metric nền đường chéo `w` (trọng số không âm từng tọa độ) co giãn tọa độ
  `i` theo `sqrt(w_i)`; chi phí Bures–Wasserstein bình phương giữa hai
  Gaussian đường chéo dưới metric đó là đúng
  `sum_i w_i * ((m_i - m'_i)^2 + (s_i - s'_i)^2)`.
- Khoảng cách OT giữa hai GMM là bài toán vận chuyển (transportation LP)
  trên các coupling thành phần với chi phí nền trên, giải exact bằng liệt
  kê đỉnh của đa diện vận chuyển.
- Một census 2D riêng xử lý hiệp phương sai **có tương quan**, nơi hạng tử
  Bures exact và xấp xỉ đường chéo của nó đều hữu tỉ nhờ chọn tham số
  Pythagore, nên sai số xấp xỉ là exact.

Kịch bản phân loại chính: GMM 2 thành phần, tọa độ 0 là tín hiệu lớp
(trung bình ±1 cộng jitter lưới), tọa độ 1 là nhiễu (nuisance) dịch chuyển
tâm; tập test 126 GMM liệt kê toàn bộ jitter × vị trí nhiễu, phân loại
1-NN theo khoảng cách OT.

## Phát hiện chính (số exact, xem `benchmarks/bench.py`)

1. **Metric học được chỉ đáng giá khi độ phủ nhiễu trong train lệch giữa
   các lớp.** Cùng lưới nhiễu cho hai lớp: mọi metric có trọng số tín hiệu
   dương đều đạt 99/126 (78,57%) như nhau — metric không thêm gì. Lưới
   lệch A{−3,1} B{−1,3}: Euclid 92/126 (73,02%), metric (4,1) hoặc
   chỉ-tín-hiệu 99/126. Một mẫu train mỗi lớp: Euclid sụp còn 70/126
   (55,56%), chỉ-tín-hiệu vẫn 99/126. Khoảng cách lưới nhiễu train
   1→8 (17→3 mẫu): Euclid 99→77/126, chỉ-tín-hiệu không đổi.
2. **Margin tuyến tính, accuracy là bậc thang.** Với `w=(u,1−u)` trên lưới
   lệch, margin (inter − intra trung bình) tăng tuyến tính đúng 4/5 mỗi
   bước 1/10, bằng 0 đúng tại Euclid `u=1/2`; accuracy chỉ chạm trần
   99/126 từ `u≥7/10` rồi phẳng — tối ưu margin xa hơn ngưỡng đó không
   mua thêm accuracy.
3. **Mục tiêu margin chọn trục giả (spurious) khi nhiễu tương quan với
   lớp trong train.** Train A ở nhiễu {−3,−1}, B ở {1,3}: margin lớn nhất
   tại `u=0` (chỉ nhiễu, margin 14 so 4 của chỉ-tín-hiệu) nhưng test chỉ
   63/126 (50,00%) so 99/126. Phạt kiểu Frobenius `λ(u²+(1−u)²)` phải
   tới λ=10 mới rời `u=0` (và chỉ tới u=1/4, test 67/126); λ=20 cho
   u=2/5, test 72/126 — regularize độ lớn không cứu được trục sai.
   Margin cũng tỉ lệ thuần theo thang metric (w=(1,1): 18, w=(10,10):
   180) nên mọi phạt độ lớn đều là lựa chọn thang đo, không phải hình học.
4. **Chia khối lượng (mass splitting) là bắt buộc.** Hai thành phần tại
   0 và 10, trọng số nguồn (p,1−p), đích (1−p,p): OT exact =
   `100·|2p−1|` (p=1/8: 75), trong khi ghép cặp thành phần mù trọng số
   báo **0** cho mọi p — hai hỗn hợp khác nhau trông giống hệt nếu bỏ qua
   trọng số.
5. **Gộp mô-men (moment matching) che cấu trúc hỗn hợp.** Hỗn hợp hai đỉnh
   ±2 và hỗn hợp lệch (1/5 tại −4, 4/5 tại 1) có cùng trung bình 0, cùng
   phương sai 4, nhưng OT thành phần = 4; so với Gaussian đơn N(0,4) là 8.
   Khoảng cách trên mô-men báo 0 cho cả hai.
6. **Xấp xỉ đường chéo mù dấu tương quan.** Hiệp phương sai tương quan
   +24/25 so −24/25 (cùng đường chéo): Bures exact = 72, xấp xỉ đường
   chéo = **0**. Hiệp phương sai hạng-1 độ dài 5 so đơn vị: exact = 17
   bất biến theo hướng quay, xấp xỉ đường chéo chạy 13 (hướng 3-4-5) tới
   17 (trục tọa độ) — sai số phụ thuộc hướng trục tiềm ẩn, đúng chỗ
   regularize giảm mơ hồ quay có thể tác động. Census 56 ứng viên hạng-1
   (bộ ba Pythagore × dấu × hoán đổi) so một tham chiếu cố định: xấp xỉ
   không bao giờ vượt exact, sai số tối đa 48, và thứ hạng hai ứng viên
   bị đảo trong 580/1540 cặp (37,66%).
7. **Khoảng cách phụ thuộc cách biểu diễn, không chỉ dữ liệu.** Cùng bốn
   điểm {−3,−1,1,3} với ba cách fit GMM cho OT tới một hỗn hợp dịch
   chuyển lần lượt 1, 3, 6 (OT đám điểm exact = 1); hai biểu diễn của
   cùng dữ liệu cách nhau tới 5. Đổi lại, ma trận chi phí co từ N² xuống
   K² phần tử (10.000 điểm → 10⁸, 16 thành phần → 256).
8. **Chiếu tiềm ẩn trộn nhiễu phá tín hiệu đơn điệu; tín hiệu nằm ở đâu
   cũng học được.** Chiếu 1D `tín hiệu + a·nhiễu`: a=0 đạt 99/126,
   a=1/4 còn 98, a=1/2 còn 90, a=1 còn 77, a=2 còn 70/126. Tín hiệu chỉ
   nằm ở độ lệch chuẩn thành phần: Euclid 12/18, chỉ-tín-hiệu 18/18.
   Tín hiệu chỉ nằm ở trọng số thành phần: Euclid 17/18, chỉ-tín-hiệu
   18/18, chỉ-nhiễu 9/18 (ngẫu nhiên).

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 8 bảng số exact
```

## English summary

An exact-arithmetic toy model of supervised optimal transport between
Gaussian mixture models, motivated by the abstract of arXiv:2612.37146
(abstract only; no reproduction of the authors' method or numbers). All
quantities are `Fraction`s: diagonal ground metrics, component-level
transportation LPs solved by vertex enumeration, and a 2-D correlated
census where the exact Bures term and its diagonal approximation are both
rational. Findings: a learned metric only helps when nuisance coverage in
training is offset between classes (Euclidean 70–92/126 vs signal-only
99/126; identical grids make every metric equal); the margin is linear in
the metric weight while accuracy is a step function saturating early;
margin maximization picks a spurious nuisance axis when nuisance correlates
with class in training, and Frobenius-style regularization barely moves
it; mass splitting is essential (weight-blind component matching reports
zero distance for distinct mixtures); moment matching hides mixture
structure (same mean/variance, OT = 4); the diagonal approximation is
blind to correlation sign (exact 72 vs approximated 0) and flips candidate
rankings in 37.66% of census pairs; and the distance depends on the GMM
representation of the same points (OT 1 vs 3 vs 6), in exchange for an
N²→K² cost-matrix compression.

## Giấy phép

MIT — xem `LICENSE`.
