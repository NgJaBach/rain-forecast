"""Tương thích giữa các phiên bản scikit-learn.

Từ scikit-learn 1.10, LogisticRegression đổi tham số C thành alpha = 1/C (cùng kết quả) và sẽ bỏ C ở 1.14.
Hàm dưới đây chọn đúng tham số theo phiên bản đang cài, để mã chạy được trên cả bản cũ lẫn bản mới.
"""
import inspect

from sklearn.linear_model import LogisticRegression


def logistic_regression(C: float, **kw) -> LogisticRegression:
    """LogisticRegression với độ mạnh điều chuẩn C, viết theo tham số mà phiên bản scikit-learn đang cài nhận."""
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / C, **kw)
    return LogisticRegression(C=C, **kw)
