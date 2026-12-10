# Day 24 · Robot · Hợp nhất cảm biến và dự đoán chuyển động

- Họ tên: Nguyễn Văn Minh · MSSV: `2A202604117` · Phiên `CS09`.
- Môi trường: Python 3.12.3, NumPy 1.26.4. Mỗi split có 4 seed theo MSSV; runner dùng seed nhiễu mặc định `0`.
- `all` chạy khi HEAD là `4a4051f`, trên mã giải có fingerprint `f8d2f4fcd206`. Commit `fcabe9b` chốt chính mã đó và dữ liệu chẩn đoán trước khi chạy `reveal`.
- Dữ liệu máy sinh: [results.json](../../src/robot/results.json) · [A.csv](../../src/robot/results/A.csv) · [B.csv](../../src/robot/results/B.csv) · [C.csv](../../src/robot/results/C.csv) · [runs.csv](../../src/robot/results/runs.csv).
- Sử dụng AI để triển khai TODO/bonus, soạn dự đoán trước khi chạy, tính bảng từ kết quả máy sinh và soạn báo cáo. Không sửa bộ mô phỏng, runner, bộ chấm hay dữ liệu đầu ra bằng tay.

## A · Lệch thời gian LiDAR

**Dự đoán ghi lúc `2026-12-10 15:09:36.911621 UTC`:** Dự đoán bù offset bằng lưới NIS giảm ATE và tăng tỷ lệ NEES trong dải so với lấy pose gần nhất ở 100–200 ms, nhất là ở khúc quay vì cùng độ lệch thời gian làm đổi hướng tia đến beacon. Nội suy không bù chỉ sửa lượng tử hóa 20 ms.

Bộ hiệu chỉnh quét `τ = 0, 20, …, 200 ms`, chạy EKF bằng odometry và đo beacon trên cùng tập scan đầu (không quá 18 s), rồi chọn `τ` có NIS trung bình nhỏ nhất. Sau đó runner so sánh lấy pose gần nhất, chia bước chuyển động tại timestamp scan và chia bước sau khi bù `τ`, mỗi phương án có/không dùng gyro. Quét offset trên tuning, chốt chế độ pose và lựa chọn gyro bằng ATE trung bình nhỏ nhất.

Với `Δt = 0,10 s` trong `A.csv`, giả sử robot chạy `v = 0,5 m/s`, quay `ω = 0,4 rad/s`, beacon cách `r = 3 m`. Mức dịch do tịnh tiến `vΔt = 0,05 m`; do quay là `rωΔt = 0,12 m` (xấp xỉ góc nhỏ `0,04 rad`). Thành phần quay minh họa lớn gấp 2,4 lần, nên timestamp sai có thể làm số đo lệch nhiều hơn khi rẽ. Hai thành phần là độ lớn theo hai hướng, không cộng thẳng thành ATE. Bảng chỉ đo cả lượt, không riêng các khúc rẽ.

ATE là RMSE vị trí 2D theo thời gian (m); NIS và NEES không có đơn vị. Các cột trong dải đếm tỷ lệ mẫu trong khoảng χ² hai phía 95% (NIS: 2 bậc tự do, NEES: 3). Trong bảng tổng hợp, mỗi dòng nguyên gốc `seed × offset` có trọng số bằng nhau; mỗi dòng đó đã tổng hợp cả lượt chạy.

| Split | Chế độ | Gyro | Số lượt | ATE (m) | NIS TB | NIS trong dải (%) | NEES trong dải (%) |
|---|---|---|---:|---:|---:|---:|---:|
| tuning | nearest | Không | 20 | 0,0616 | 2,417 | 93,13 | 33,82 |
| tuning | nearest | Có | 20 | 0,0687 | 7,985 | 81,61 | 21,33 |
| tuning | interpolated | Không | 20 | 0,0622 | 2,417 | 93,18 | 33,44 |
| tuning | interpolated | Có | 20 | 0,0694 | 8,079 | 81,56 | 20,97 |
| tuning | compensated | Không | 20 | **0,0283** | 2,123 | 94,65 | 75,52 |
| tuning | compensated | Có | 20 | 0,0349 | 3,975 | 87,07 | 56,32 |
| eval | compensated | Không | 20 | 0,0354 | 2,147 | 94,26 | 67,06 |

Kiểm dự đoán tại 100 ms trên tuning, không gyro: `nearest → interpolated → compensated` cho ATE `0,0584 → 0,0586 → 0,0282 m`, NIS trong dải `93,21 → 93,12 → 94,66%`, NEES trong dải `22,53 → 22,54 → 76,46%`. NIS trung bình giảm từ `2,373` xuống `2,126` sau bù; lưới ước lượng được đúng 100 ms ở bốn seed. Tại 200 ms, ATE giảm `0,1049 → 0,0282 m`, NEES trong dải tăng `0,61 → 76,46%` khi bù thay vì lấy mẫu gần nhất. Như dự đoán, nội suy đơn thuần không xử lý được offset; khác biệt nhỏ ở 0 ms còn chịu tác động của cách chia bước và nhiễu. Gyro không cải thiện trên tuning: bias/trôi không có trong trạng thái, trong khi phương sai gia số gyro nhỏ, nên bộ lọc dễ quá tin góc dự báo. Eval chỉ kiểm cấu hình đã chốt; ATE cao nhất `0,05865 m`, NIS và NEES trong dải thấp nhất `93,97%` và `42,42%`.

## B · Dự đoán người đi bộ và luật dừng

**Dự đoán ghi lúc `2026-12-10 15:09:37.420642 UTC`:** Dự đoán CV có FDE thấp nhất cho người đi đều; CTRV có lợi ở 2–3 s khi người quay đều và lịch sử hướng đủ sạch. Luật dự đoán có thể giảm dừng thừa nhưng tăng dừng sót khi người đổi hướng hoặc tăng tốc; độ phủ 3 sigma của nhóm sai mô hình thấp hơn nhóm đi đều.

ADE là sai số Euclid trung bình trên các bước 0,1 s, FDE là sai số tại cuối horizon; miss là `FDE > 0,5 m`. Chỉ chấm quỹ đạo khi có track ghép được trong 0,5 m; các mẫu thiếu track vẫn nằm trong mẫu số của bảng dừng. Các so sánh quỹ đạo gộp theo số mẫu `n` của 4 seed, không coi các seed có số track hợp lệ bằng nhau.

Runner chọn mức nhiễu gia tốc của tracker bằng FDE trung bình của **CV**, cho các nhóm kiểu × horizon cùng trọng số mỗi seed, rồi trung bình 4 seed tuning. Với `σₐ = 0,5 / 1 / 2 / 4 m/s²`, FDE tuning lần lượt `1,786 / 1,708 / 1,656 / 1,700 m`; chọn `σₐ = 2 m/s²`. B dùng định vị mặc định của runner (bù offset có gyro), không lấy lại cấu hình A.

**Eval**, mỗi ô là `ADE (m) / FDE (m) / miss (%)`. HOTA và IDF1 thấp nhất qua 4 seed là `0,36240` và `0,38423`; FDE CV tổng hợp cao nhất theo cách của verifier là `1,61599 m`.

| Kiểu thật | Horizon (s) | n | CV | CTRV | Đứng yên |
|---|---:|---:|---|---|---|
| Đi đều | 1 | 326 | 0,258 / 0,411 / 27,3 | 0,278 / 0,475 / 39,3 | 0,637 / 1,102 / 100,0 |
| Đi đều | 2 | 326 | 0,460 / 0,893 / 60,1 | 0,559 / 1,184 / 75,8 | 1,146 / 2,096 / 100,0 |
| Đi đều | 3 | 326 | 0,721 / 1,558 / 80,4 | 0,941 / 2,162 / 91,4 | 1,635 / 3,028 / 100,0 |
| Quay đều | 1 | 437 | 0,346 / 0,659 / 75,7 | 0,244 / 0,368 / 20,6 | 0,734 / 1,288 / 100,0 |
| Quay đều | 2 | 437 | 0,832 / 1,955 / 100,0 | 0,389 / 0,672 / 57,2 | 1,329 / 2,415 / 100,0 |
| Quay đều | 3 | 437 | 1,532 / 3,794 / 100,0 | 0,538 / 0,966 / 73,0 | 1,861 / 3,298 / 100,0 |
| Đi–dừng | 1 | 302 | 0,298 / 0,501 / 41,4 | 0,327 / 0,577 / 48,0 | 0,444 / 0,736 / 63,9 |
| Đi–dừng | 2 | 302 | 0,573 / 1,167 / 81,1 | 0,659 / 1,359 / 82,5 | 0,764 / 1,365 / 77,2 |
| Đi–dừng | 3 | 302 | 0,921 / 1,998 / 97,4 | 1,049 / 2,210 / 95,4 | 1,073 / 1,954 / 89,1 |
| Ngẫu nhiên | 1 | 394 | 0,424 / 0,785 / 70,6 | 0,414 / 0,765 / 62,2 | 0,676 / 1,147 / 100,0 |
| Ngẫu nhiên | 2 | 394 | 0,893 / 1,862 / 89,1 | 0,868 / 1,804 / 88,8 | 1,158 / 2,007 / 100,0 |
| Ngẫu nhiên | 3 | 394 | 1,435 / 3,068 / 96,4 | 1,373 / 2,828 / 94,9 | 1,562 / 2,639 / 100,0 |

Dự đoán đúng về thứ hạng người đi đều và quay đều: ở 3 s, CTRV giảm FDE người quay từ 3,794 m xuống 0,966 m vì ngoại suy cung thay vì tiếp tuyến; nó cũng tốt hơn CV ngay ở 1 s. Ngược lại, ước lượng tốc độ quay từ lịch sử nhiễu làm CTRV uốn sai đối với người đi đều. Đứng yên cho FDE thấp nhất ở 3 s của đi–dừng và đi ngẫu nhiên, nhưng không có ADE thấp nhất: dự đoán điểm cuối gần hơn không có nghĩa là bám đúng đường. Miss 100% vẫn có thể đi cùng FDE trung bình thấp hơn nếu mọi sai số cuối đều vượt ngưỡng 0,5 m.

[Schöller và cộng sự (2020), Bảng I, mục V](https://arxiv.org/html/1903.07933v3) so trên 5 cảnh video ETH/UCY thực, giữ lại một cảnh mỗi lượt và dự đoán 4,8 s. CV một quỹ đạo đạt ADE/FDE trung bình 0,39/0,83 m, tốt hơn các mô hình không lấy mẫu được so sánh. Kết quả best-of-20 là giao thức khác, không đem so trực tiếp với một quỹ đạo. Lab dùng vận tốc ước lượng bởi tracker LiDAR chứ không dùng dịch chuyển giữa hai vị trí quan sát của bài báo; có che khuất, rẽ đều và đi–dừng có chủ đích, và horizon chỉ 1–3 s. Kết luận phù hợp là **CV phải là baseline**, không phải CV luôn thắng. Một bước rẽ đột ngột có thể làm cả CV lẫn CTRV sai; nhiều giả thuyết quỹ đạo sẽ hữu ích nếu đánh giá cả xác suất và sai số, không chỉ chọn quỹ đạo tốt nhất sau khi biết đáp án.

Luật xấu nhất lấy `vₕ = 1,6 m/s`: thời gian phản ứng `Tᵣ = 0,15 s`, thời gian hãm `Tₛ = 0,5 s`, robot `vᵣ = 0,5 m/s`, gia tốc hãm `a = 1 m/s²`. Do đó `Sₕ = 1,04 m`, `Sᵣ = 0,075 m`, `Sₛ = 0,125 m`; với `Z_d = 0,2 m` và `Z_r = 0,05 m`, `Sₚ = 1,49 + C` (1,59 m hoặc 2,69 m). Nếu tăng `vₕ` lên 2,0 m/s ở `C = 1,2 m`, `Sₚ = 2,95 m`. [Marvel và Norcross](https://pmc.ncbi.nlm.nih.gov/articles/PMC5117641/) bàn về mức 2,0 m/s để tính đến chuyển động nhanh và bất định phát hiện người; đây là phép tính minh họa với hằng số của lab, không áp dụng một chuẩn an toàn cho robot thật. Luật dự đoán thay `Sₕ` bằng quãng tiến về robot theo CV trong `0,65 s`, kẹp ở 0, và `Z_d` bằng `3σ` theo phương tiếp cận. Ground truth của bộ chấm dùng khoảng cách nhỏ nhất dưới 0,5 m trong 2 s; thiếu track thì cả hai luật dừng bảo thủ.

**Eval**, cộng số lần theo người × thời điểm qua 4 seed; mẫu số của dừng sót là 46 lượt nguy hiểm, của dừng thừa là `1792 − 46 = 1746` lượt không nguy hiểm:

| C (m) | Luật | Dừng sót | Dừng thừa | Thiếu track | Nguy hiểm | Tổng |
|---:|---|---:|---:|---:|---:|---:|
| 0,1 | Xấu nhất | 16 | 394 | 333 | 46 | 1792 |
| 0,1 | Dự đoán | 19 | 376 | 333 | 46 | 1792 |
| 1,2 | Xấu nhất | 6 | 546 | 333 | 46 | 1792 |
| 1,2 | Dự đoán | 7 | 500 | 333 | 46 | 1792 |

Đúng như dự đoán, đổi sang luật dự đoán giảm 18 lượt dừng thừa ở `C = 0,1 m` nhưng thêm 3 lượt dừng sót; ở `C = 1,2 m` đổi 46 lượt dừng thừa lấy thêm 1 lượt dừng sót. Tăng `C` giảm dừng sót nhưng chưa loại hết vì ngưỡng dựa trên trạng thái hiện tại và một khoảng chuẩn bị 0,65 s, còn bộ chấm xét nguy hiểm trong 2 s. Không đánh đổi rủi ro bỏ sót chỉ để báo ít lần can thiệp hơn.

Độ phủ **một phía** 3σ ở 0,65 s, chỉ trên mẫu có track: `cv_right = 321/326 = 98,47%`; `cv_wrong = 1121/1133 = 98,94%`. Cả hai dưới mức Gaussian lý tưởng **99,87%**. Nhóm sai mô hình không thấp hơn nhóm đúng trên tập này, trái dự đoán. Nhóm `cv_wrong` gộp ba kiểu, có covariance phụ thuộc trạng thái tracker, còn nhãn `cv_right` không đảm bảo hướng/vận tốc tracker chính xác hay người không đổi hướng ở biên. Các mẫu gần nhau về thời gian cũng không phải thử nghiệm độc lập.

## C · Phát hiện lỗi cảm biến

**Dự đoán ghi lúc `2026-12-10 15:09:37.801495 UTC`:** Dự đoán CUSUM báo sớm hơn NIS cửa sổ khi gyro trôi chậm vì tích lũy sai lệch có dấu theo từng cảm biến. Bước nhảy timestamp sẽ hiện rõ ở residual chu kỳ quét; NIS cửa sổ có thể làm loãng thay đổi ngắn và không định vị được kênh nếu nhiễu nền cao.

CUSUM dùng residual tốc độ bánh, chênh tốc độ quay gyro–bánh, và chênh chu kỳ scan. Hai kênh tốc độ được lấy trung bình trượt trong khoảng 3 s; kênh timestamp giữ từng mẫu để không san phẳng bước nhảy. Chuẩn hóa bằng median và `1,4826 × MAD` của phần nền (tối đa 10 s hoặc 1/3 lượt, có sàn nhiễu), sau đó tích lũy phần vượt mức tham chiếu 2,4. NIS cửa sổ báo khi trung bình NIS 20 mẫu vượt `h`, rồi gán kênh có residual nổi bật. `h` bằng nhau không có nghĩa là cùng mức báo giả vì hai phương pháp dùng thang điểm khác nhau. Thời điểm đầu tiên báo là đầu ra chẩn đoán, không phải thời điểm bắt đầu lỗi.

### Tuning: so tại cùng seed và h

Mỗi ô là `delay (s) / false_alarms_per_min (lần/phút)`. Lỗi tuning bắt đầu tại 25 s. `*` nghĩa là `delay_censored=True`: 35 s là phần thời gian quan sát còn lại, không phải thời gian phát hiện. Ở lượt sạch không có độ trễ để đo. Báo giả là sự kiện bắt đầu trước thời điểm có lỗi, hoặc trên toàn lượt sạch, chia theo thời gian tương ứng tính bằng phút.

| Seed | Lỗi thật | h | NIS cửa sổ | CUSUM |
|---|---|---:|---|---|
| 7603407445764059892 | Không | 4 | – / 0,00 | – / 2,00 |
| 7603407445764059892 | Không | 5 | – / 0,00 | – / 2,00 |
| 10172873742400857558 | Trượt bánh | 4 | 35,00* / 0,00 | 2,68 / 0,00 |
| 10172873742400857558 | Trượt bánh | 5 | 35,00* / 0,00 | 2,78 / 0,00 |
| 6519966797822793477 | Trôi gyro | 4 | 13,81 / 0,00 | 35,00* / 0,00 |
| 6519966797822793477 | Trôi gyro | 5 | 13,81 / 0,00 | 35,00* / 0,00 |
| 2888333309476361073 | Nhảy LiDAR | 4 | 35,00* / 0,00 | 0,14 / 2,40 |
| 2888333309476361073 | Nhảy LiDAR | 5 | 35,00* / 0,00 | 0,14 / 2,40 |

Ở mỗi h, NIS cửa sổ không phát hiện đúng kênh trong 2/3 lượt có lỗi; CUSUM không phát hiện 1/3. Dự đoán về gyro **không đúng** trên tuning: CUSUM không báo đúng kênh trong lượt trôi, còn NIS cửa sổ có sự kiện đúng sau 13,81 s (báo đầu ở nhầm kênh bánh). Trung bình trượt và chuẩn hóa có thể làm phần trôi nhỏ không vượt đủ mức tham chiếu. Dự đoán về timestamp **đúng**: CUSUM nhận ra bước nhảy gần một chu kỳ scan, nhưng có báo gyro giả trước lỗi. CUSUM cũng nhanh hơn với trượt bánh; NIS cửa sổ ít báo giả hơn trên tuning, không đồng nghĩa là phát hiện đúng hơn. Loss của runner là `delay + 30 × (không đúng lần báo đầu) + 10 × số báo giả`; trung bình bốn seed lần lượt là `43,453` cho NIS ở cả hai h, và `39,455 / 39,480` cho CUSUM ở h = 4 / 5. Chốt **CUSUM, h = 4** trước reveal.

### Eval: chỉ cấu hình đã chốt

`diagnose`: `2026-12-10 15:22:38.582922 UTC` → commit `fcabe9b` → `reveal`: `2026-12-10 15:23:18.878614 UTC`. Bảng so chẩn đoán đã lưu với nhãn chỉ mở ở bước cuối:

| Seed | Lỗi thật / bắt đầu (s) | Báo đầu / thời điểm (s) | Trễ sự kiện đúng (s) | Censored | Báo giả/phút | Đúng lần đầu |
|---|---|---|---:|---|---:|---|
| 8410819763763453806 | LiDAR / 30,84 | Gyro / 16,98 | 0,19 | Không | 1,95 | Không |
| 16518294844680399707 | Gyro / 27,68 | Gyro / 36,99 | 9,31 | Không | 0,00 | Có |
| 6084637590615234811 | LiDAR / 26,35 | LiDAR / 26,55 | 0,20 | Không | 0,00 | Có |
| 4936288607889549595 | Bánh / 23,16 | Bánh / 24,59 | 1,43 | Không | 0,00 | Có |

Đúng lần đầu 3/4; cả bốn có sự kiện đúng sau onset (không lượt nào censored). Seed đầu minh họa vì sao trễ 0,19 s không đồng nghĩa chẩn đoán đúng: đã có một báo gyro sai trước khi LiDAR nhảy. Trễ lớn nhất là 9,31 s và báo giả lớn nhất 1,95 lần/phút. Không có kết quả NIS cửa sổ trên eval, nên không suy ra CUSUM nhanh hơn NIS ở seed gyro eval chỉ từ lượt này.

## Bonus

- **CI heading:** với 179° và −179°, phương sai cả hai là `0,04 rad²`, thu được `−π rad`, phương sai vẫn `0,04 rad²`, không giảm giả tạo do giả định độc lập. Tối ưu CI vô hướng với hai phương sai khác nhau chọn nguồn có phương sai nhỏ hơn.
- **Retrodiction:** kiểm với `F=[[1,1],[0,1]]`, `Q=0,01I`, `x_cũ=(0,1)`, `P_cũ=diag(0,5; 0,2)`, số đo vị trí `z=0,2` và `R=0,1`. Cập nhật trễ cho trạng thái hiện tại `(1,166667; 1)` và covariance `[[0,293333; 0,2], [0,2; 0,21]]`, khớp cập nhật ở thời điểm cũ rồi truyền tới hiện tại. Từ hiệp phương sai hiện tại suy ngược `P_cũ = F⁻¹(P−Q)F⁻ᵀ` rồi dùng hiệp phương sai chéo `F P_cũ Hᵀ` để cập nhật hiện tại. Giả định `F` khả nghịch, `P−Q` nửa xác định dương và nhiễu quá trình độc lập với phép đo cũ.
- **CUSUM drift:** `cusum_delay([.01,.03,.1], seed=4)` cho độ trễ lần lượt `2,8; 2,8; 2,4 s`, với dốc theo đơn vị residual chuẩn hóa mỗi giây. Cùng một hiện thực nhiễu, dốc lớn nhất báo sớm hơn; hai dốc nhỏ bằng nhau. Mô phỏng chạy 120 s ở 10 Hz, thêm drift sau 10 s, với CUSUM `ν = 0,5`, `h = 4,5`; chỉ lấy mẫu báo đầu sau onset để tính độ trễ. Một seed không đủ để kết luận kỳ vọng độ trễ hay mức báo giả.

## Giới hạn và tái lập

- Đây là world 2D với beacon đã biết, lỗi đơn, và cửa sổ đầu được dùng như nền sạch. A chỉ ước lượng một offset cố định; không tự hiệu chỉnh lại sau bước nhảy. Gyro nội suy truyền phương sai của các mẫu gốc trong mỗi bước nhưng EKF không mô hình tương quan giữa các bước có chung mẫu biên hoặc bias chậm. NIS/NEES là kiểm tra nhất quán, không phải bằng chứng mẫu độc lập.
- Bộ dừng chỉ là minh họa, không chứng nhận ISO hoặc dùng trực tiếp cho robot thật. Mẫu thiếu track bị loại khi chấm độ phủ/quỹ đạo nhưng vẫn tính trong luật dừng; các mẫu thời gian có phụ thuộc, nên không coi độ phủ quan sát là xác suất an toàn.
- Chạy từ `src/robot`: `python -m pip install -r requirements.txt`, sau đó `python verify.py --mssv 2A202604117 --rerun`. Kết quả `--rerun`: **56/56 mục PASS**, không có WARN; A–C khớp trong dung sai `1e-4` và diagnose không dùng ground truth tái lập được. Pytest: **56 đạt, 1 bỏ qua**. Test bị bỏ qua là đối chiếu HOTA với repo gốc (cần đặt `TRACK4_SIM`); các test chức năng và bonus còn lại không cần dữ liệu ngoài.
