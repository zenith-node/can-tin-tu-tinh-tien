# CP5 · Bước 5.2 — Toàn bộ website trong MỘT file, viết bằng Streamlit (không cần điền gì, đọc để hiểu)
import glob, json
from collections import Counter
import numpy as np
import pandas as pd
import torch
import streamlit as st
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

st.set_page_config(page_title="Căng tin tự tính tiền", page_icon="🍜")

# 1. Con mắt + bộ nhớ (giống CP2 và Bước 5.1). @st.cache_resource: chỉ nạp MỘT lần cho mọi khách
@st.cache_resource
def nap_may():
    xu_ly = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    mat = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    bo_nho = np.load("bo_nho.npz")
    return xu_ly, mat, bo_nho["X"].astype(np.float32), bo_nho["y"], bo_nho["anh"]

xu_ly, mat, Xn_hoc, y_hoc, ANH_NHO = nap_may()
THUC_DON = json.load(open("thuc_don.json", encoding="utf-8"))
KHACH = sorted(glob.glob("khach/*.jpg"))

def tien(so):
    return f"{so:,}".replace(",", ".") + "đ"

# 2. Nhận diện bằng KNN cosine (giống CP4 · Bước 4.1)
def nhan_dien(anh, k=5):
    with torch.no_grad():
        v = mat(**xu_ly(images=[anh], return_tensors="pt")).pooler_output.numpy()[0]
    v = v / np.linalg.norm(v)
    giong = Xn_hoc @ v
    top = np.argsort(-giong)[:k]
    mon, so_phieu = Counter(y_hoc[top]).most_common(1)[0]
    return mon, so_phieu / k, top, giong[top]

# 3. Giao diện: mỗi lệnh st.… vẽ một thứ lên trang web, từ trên xuống dưới
st.title("🍜 Căng tin tự tính tiền")
st.caption("Chụp từng món → máy nhận ra món, báo giá, cộng hóa đơn. Dự án Toán AI Thực Chiến 2026")
nguong = st.slider("Độ chắc chắn tối thiểu — thấp hơn thì mời nhân viên", 0.2, 1.0, 0.6, 0.2)
tab1, tab2, tab3 = st.tabs(["📸 Quét 1 món", "🧾 Tính tiền cả khay", "📋 Thực đơn"])

with tab1:
    tep = st.file_uploader("Chụp / tải ảnh một món", type=["jpg", "jpeg", "png", "webp"])
    mau = st.selectbox("… hoặc thử ảnh khách chụp mẫu", [""] + KHACH,
                       format_func=lambda p: "(chọn ảnh mẫu)" if p == "" else f"Ảnh mẫu {KHACH.index(p) + 1}")
    anh = Image.open(tep) if tep else (Image.open(mau) if mau else None)
    if anh is not None:
        anh = anh.convert("RGB")
        mon, chac, top, giong = nhan_dien(anh)
        ten, gia = THUC_DON[mon]
        trai, phai = st.columns([1, 2])
        trai.image(anh, width=230)
        with phai:
            if chac < nguong:
                st.warning(f"⚠️ Chưa chắc chắn ({chac:.0%}) — mời nhân viên kiểm tra. Máy nghiêng về: **{ten}**")
            else:
                st.success(f"✅ **{ten} — {tien(gia)}** · độ chắc chắn {chac:.0%}")
            st.write("5 ảnh giống nhất trong bộ nhớ của máy:")
            st.image([ANH_NHO[i] for i in top], width=90,
                     caption=[f"{THUC_DON[y_hoc[i]][0]} · {g:.2f}" for i, g in zip(top, giong)])

with tab2:
    ds_tep = st.file_uploader("Tải ảnh từng món trên khay", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
    if ds_tep:
        dong, tong, can_kiem = [], 0, 0
        for i, t in enumerate(ds_tep, 1):
            mon, chac, _, _ = nhan_dien(Image.open(t).convert("RGB"))
            ten, gia = THUC_DON[mon]
            if chac < nguong:
                dong.append([i, f"⚠️ {ten}?", f"{chac:.0%}", "nhân viên kiểm tra"]); can_kiem += 1
            else:
                dong.append([i, ten, f"{chac:.0%}", tien(gia)]); tong += gia
        st.metric("🧾 Tổng tiền", tien(tong))
        if can_kiem:
            st.warning(f"⚠️ {can_kiem} món cần nhân viên kiểm tra")
        st.dataframe(pd.DataFrame(dong, columns=["#", "Món", "Chắc chắn", "Giá"]), hide_index=True)

with tab3:
    st.dataframe(pd.DataFrame([[t, tien(g)] for t, g in THUC_DON.values()], columns=["Món", "Giá"]), hide_index=True)
