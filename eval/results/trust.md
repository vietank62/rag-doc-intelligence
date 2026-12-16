# Kiểm chứng trust score

| So sánh | Số câu đúng/sai | AUROC trust | AUROC hỗ trợ TB | AUROC hỗ trợ min |
|---|---|---|---|---|
| Đúng vs Lạc đề | 41/41 | 0.952 | 0.946 | 0.940 |
| Đúng vs Sai chi tiết | 41/41 | 0.808 | 0.817 | 0.803 |
| Trả lời thật (đúng vs sai) | 7/0 | chưa đủ câu sai | - | - |

| Nhóm | Số câu | Trust trung bình | Bị gắn cờ (trust < 0.5) |
|---|---|---|---|
| Đáp án đúng | 41 | 0.711 | 7.3% |
| Lạc đề | 41 | 0.306 | 90.2% |
| Sai chi tiết | 41 | 0.515 | 43.9% |
| Trả lời thật của hệ thống | 7 | 0.698 | 14.3% |

Thời gian: 1.2s/mẫu; NLI chạy 576 cặp trong 152s (0.26s/cặp, kiểu số torch.float32)
