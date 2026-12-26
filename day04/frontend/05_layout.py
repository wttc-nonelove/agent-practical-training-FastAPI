"""
布局组件：侧边栏、列、折叠面板、容器
运行：streamlit run 05_layout.py
"""
import streamlit as st

st.set_page_config(page_title="布局组件", page_icon="📐", layout="wide")

st.title("📐 布局组件")

# 侧边栏
with st.sidebar:
    st.header("⚙️ 设置")
    theme = st.selectbox("主题", ["亮色", "暗色"])
    st.caption("侧边栏适合放设置项")

# 列布局
st.header("1. 列布局")
col1, col2 = st.columns(2)
with col1:
    st.info("左列")
with col2:
    st.success("右列")

# 不等宽列
col1, col2, col3 = st.columns([1, 2, 1])
with col1:
    st.write("窄")
with col2:
    st.write("宽（占2份）")
with col3:
    st.write("窄")

# 折叠面板
st.header("2. 折叠面板")
with st.expander("点击展开"):
    st.write("折叠起来的内容")

# 容器
st.header("3. 容器")
with st.container(border=True):
    st.write("带边框的容器")

# 占位符
st.header("4. 占位符")
placeholder = st.empty()
placeholder.text("这段文字会被替换")
if st.button("替换"):
    placeholder.success("✅ 被替换了！")

# 提示框
st.info("💡 蓝色信息")
st.success("✅ 绿色成功")
st.warning("⚠️ 黄色警告")
st.error("❌ 红色错误")