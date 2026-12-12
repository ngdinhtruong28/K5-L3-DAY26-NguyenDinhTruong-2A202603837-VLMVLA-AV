# Báo cáo Day 26 · Nhánh AV

- Họ tên: Nguyen Dinh Truong
- MSSV: 2A202603837
- Repo: K5-L3-DAY26-NguyenDinhTruong-2A202603837-VLMVLA-AV

Các kết quả dưới đây là mô phỏng trên AI20K-AV-SIM, không phải xe thật. Mình đã cài guard hợp đồng, cổng bất định, kiểm tra lane/TTC, vòng kín takeover, hand-back và ghi nhãn authority.

## 0. Dự đoán và kết quả

- A: Dự đoán tau 0.4 cân bằng tốt và uncertainty phát hiện lỗi `unsure` tốt hơn `confident`. Kết quả: đúng một phần; tau 0.4 được chọn, AUROC `unsure` = 0.903 nhưng `confident` = 0.292.
- B: Dự đoán guard lane + TTC 3 s giảm va chạm hơn contract-only. Kết quả: sai theo tiêu chí chọn tự động; bộ chọn chọn `none` trên tuning, nhưng guard vẫn là cơ chế bảo vệ proposal sai.
- C: Dự đoán latency lớn cần stale gate. Kết quả: đúng ở latency 1–2 s; eval bật stale đạt 5/5 ở cả 1 s và 2 s, trong khi tắt stale đạt lần lượt 4/5.
- E: Dự đoán replan an toàn hơn resume. Kết quả: không đúng cho mọi điều kiện; eval busy cả hai đạt 5/5, quiet resume đạt 5/5 còn quiet replan 4/5.

## 1. Bất định và guard

Trên eval, tau được chọn là `0.4`: 5/5 tới đích, 0 va chạm, takeover trung bình 3.20/lần chạy, `takeover_frac` 0.533. AUROC vote uncertainty là 0.513 chung, 0.903 cho `unsure`, 0.292 cho `confident`; vì lỗi confident có K mẫu đồng thuận nên cổng tau không thể phát hiện được.

Thiết kế guard gồm contract, stale observation, lane occupancy và TTC. `claim_reasons` kiểm tra làn đích và làn hiện tại, còn `run_episode` kiểm tra lại proposal đang chạy ở mỗi bước. Guard `none` được bộ chọn B chọn theo thứ tự tiêu chí của lab trên tuning, nhưng kết quả tham khảo của guard này là 4/5 tới đích và 1/5 va chạm; vì vậy không nên diễn giải “ít takeover” là an toàn hơn.

TN A eval với tau 0.4 có takeover/lần = 3.20. TN B eval với guard none có takeover/lần = 0.00.

## 2. Độ trễ và stale gate

Ở eval, với stale gate bật:

| Latency | Kết quả | Takeover/lần | takeover_frac |
|---|---:|---:|---:|
| 0.25 s | 5/5, 0 va chạm | 3.40 | 0.53 |
| 0.5 s | 5/5, 0 va chạm | 3.20 | 0.53 |
| 1.0 s | 5/5, 0 va chạm | 1.00 | 0.97 |
| 2.0 s | 5/5, 0 va chạm | 1.00 | 0.96 |

Ở latency 1–2 s, stale gate loại proposal có quan sát cũ hơn `STALE_S = 1.5 s`; giá phải trả là human authority chiếm phần lớn số bước và thời gian hoàn thành tăng lên.

## 3. Hand-back và dữ liệu

Forced takeover dài 2 s được chạy ở thời điểm busy/quiet. Eval busy: `replan` đạt 5/5, takeover 5.00/lần, reject sau hand-back 0.60; `resume` đạt 5/5, takeover 2.00/lần, reject sau hand-back 1.00. Eval quiet: `replan` đạt 4/5, có 1 va chạm; `resume` đạt 5/5, 0 va chạm. Đối chứng không ép, replan đạt 5/5 và takeover 3.20/lần.

`resume` giữ lại plan cũ nên giảm số lần hỏi lại nhưng có thể tái sử dụng plan đã cũ; `replan` chờ proposal mới nên thận trọng hơn nhưng tăng thời gian human authority. File `frames.csv` có 1071 frame, trong đó 687 frame human takeover, chia thành 8 đoạn. Mỗi frame có authority, `is_takeover`, segment id và action; các nhãn này có thể dùng để tách dữ liệu expert, nhưng dữ liệu mô phỏng và expert script không đại diện đầy đủ cho người lái thật.

TN E eval busy replan có takeover/lần = 5.00 và reject sau hand-back = 0.60; TN E eval busy resume có takeover/lần = 2.00 và reject sau hand-back = 1.00.

## 4. Giới hạn

1. ToyVLM đọc traffic đặc quyền và tiêm lỗi được lập trình, không phải VLM thật.
2. Human driver là expert script, nên takeover không phản ánh độ trễ hay sai sót của người thật.
3. Cảm biến là object list nhiễu/dropout và giao thông chạy theo kịch bản cố định, không phải pipeline camera/LiDAR đầy đủ.
4. Latency là tham số đặt trước, không phải phép đo hệ thống triển khai thực tế.

## 5. Kiểm tra

- `python -m pytest -q`: 21 passed.
- `python verify.py --rerun`: chạy kiểm tra consistency của code, kết quả và báo cáo.

## Ghi nhận hỗ trợ

Có dùng trợ lý AI để rà soát cấu trúc lab, hỗ trợ triển khai các hàm TODO trong `solution.py`.
