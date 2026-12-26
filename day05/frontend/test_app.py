import streamlit as st

st.set_page_config(
    page_title="智能私人秘书", 
    page_icon=":robot_face:", 
    layout="wide"
)

# 标题
st.title("智能私人秘书助手")
st.write("欢迎使用智能私人秘书系统！请在左侧输入主人的问题或需求，我将尽力为主人提供帮助。")

# 交互
name = st.text_input("请输入你的名字")
if st.button("打招呼"):
    if name:
        st.success(f"你好，{name}！欢迎来到Streamlit世界！")
    else:
        st.warning("请先输入名字")

# 滑块
value = st.slider("选择一个数字", 0, 100, 50)
st.write(f"你选了：{value}")

"""
文本展示组件：标题、段落、Markdown、分割线
运行：streamlit run 02_text.py
"""

st.set_page_config(page_title="文本组件", page_icon="📝")

st.title("📝 文本展示组件")
st.caption("掌握所有文本相关的组件")

st.header("1. 标题层级（从大到小）")
st.title("st.title — 一级标题")
st.header("st.header — 二级标题")
st.subheader("st.subheader — 三级标题")

st.header("2. 普通文本")
st.write("st.write — 通用输出，支持 Markdown")
st.text("st.text — 纯文本，不支持 Markdown")
st.caption("st.caption — 小号灰色注释文字")

st.header("3. Markdown 支持")
st.markdown("""
**加粗** 和 *斜体*，`行内代码`，~~删除线~~，
- 列表项1
- 列表项2
""")

st.header("4. 分割线")
st.divider()
st.markdown("---")  # 两种写法效果一样

st.info("💡 st.markdown 支持完整 Markdown 语法")