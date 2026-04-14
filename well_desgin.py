# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from typing import List

# -------------------------
# Config / ثوابت
# -------------------------
DEFAULT_CASING_SPECS_CSV = "casing_specs.csv"
DEFAULT_API_COLLAPSE_CSV = "api_collapse_table.csv"

DEFAULT_CASING_SPECS = [
    {"Name":"5.5in 15.5lb", "OD_in":5.5, "Weight_lbft":15.5, "t_in":0.25, "ID_in":5.0, "Grade":"J55"},
    {"Name":"7in 23lb", "OD_in":7.0, "Weight_lbft":23.0, "t_in":0.28, "ID_in":6.44, "Grade":"N80"},
    {"Name":"9.625in 47lb", "OD_in":9.625, "Weight_lbft":47.0, "t_in":0.545, "ID_in":8.535, "Grade":"P110"},
]

DEFAULT_API_COLLAPSE = [
    {"Grade":"J55","D_over_t":8,"Collapse_psi":12000},
    {"Grade":"J55","D_over_t":10,"Collapse_psi":10000},
    {"Grade":"J55","D_over_t":12,"Collapse_psi":8500},
    {"Grade":"J55","D_over_t":15,"Collapse_psi":6500},
    {"Grade":"N80","D_over_t":8,"Collapse_psi":14000},
    {"Grade":"N80","D_over_t":10,"Collapse_psi":12000},
    {"Grade":"N80","D_over_t":12,"Collapse_psi":10000},
    {"Grade":"N80","D_over_t":15,"Collapse_psi":8000},
    {"Grade":"L80","D_over_t":8,"Collapse_psi":15000},
    {"Grade":"L80","D_over_t":10,"Collapse_psi":13000},
    {"Grade":"L80","D_over_t":12,"Collapse_psi":11000},
    {"Grade":"L80","D_over_t":15,"Collapse_psi":9000},
    {"Grade":"P110","D_over_t":8,"Collapse_psi":18000},
    {"Grade":"P110","D_over_t":10,"Collapse_psi":15500},
    {"Grade":"P110","D_over_t":12,"Collapse_psi":13000},
    {"Grade":"P110","D_over_t":15,"Collapse_psi":10500},
]

GRADE_YIELD = {
    "J55": 55000,
    "N80": 80000,
    "L80": 80000,
    "P110": 110000,
}

# -------------------------
# Helper functions / دوال مساعدة
# -------------------------
@st.cache_data
def load_casing_specs(csv_path: str = DEFAULT_CASING_SPECS_CSV) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path)
        required = {"Name","OD_in","t_in","ID_in","Weight_lbft","Grade"}
        if not required.issubset(set(df.columns)):
            raise ValueError("casing_specs.csv missing required columns")
        return df
    except Exception:
        return pd.DataFrame(DEFAULT_CASING_SPECS)

@st.cache_data
def load_api_collapse_table(csv_path: str = DEFAULT_API_COLLAPSE_CSV) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path)
        required = {"Grade","D_over_t","Collapse_psi"}
        if not required.issubset(set(df.columns)):
            raise ValueError("api_collapse_table.csv missing required columns")
        return df
    except Exception:
        return pd.DataFrame(DEFAULT_API_COLLAPSE)

def ppg_to_psi(ppg: float, depth_ft: float) -> float:
    return 0.052 * ppg * depth_ft

def psi_to_ppg(psi: float, depth_ft: float) -> float:
    return psi / (0.052 * depth_ft) if depth_ft > 0 else 0.0

def burst_capacity_barlow(od_in: float, t_in: float, yield_psi: float,
                          thread_reduction: float = 0.9, corrosion_allowance: float = 0.0) -> float:
    t_eff = max(1e-6, t_in - corrosion_allowance)
    P_barlow = (2.0 * yield_psi * t_eff) / od_in
    return P_barlow * thread_reduction

def collapse_capacity_from_api(od_in: float, t_in: float, grade: str, api_table_df: pd.DataFrame) -> float:
    D_over_t = od_in / max(1e-6, t_in)
    dfg = api_table_df[api_table_df["Grade"] == grade].copy()
    if dfg.empty:
        st.warning(f"No API collapse curve for grade {grade}. Using empirical fallback.")
        a0, a1, a2 = 5000.0, -120.0, 1.2
        yield_factor = GRADE_YIELD.get(grade, 80000) / 80000.0
        return max(0.0, (a0 + a1 * D_over_t + a2 * (D_over_t ** 2)) * yield_factor)
    dfg = dfg.sort_values("D_over_t")
    x = dfg["D_over_t"].values
    y = dfg["Collapse_psi"].values
    if D_over_t <= x[0]:
        return float(np.interp(D_over_t, x[:2], y[:2])) if len(x) >= 2 else float(y[0])
    if D_over_t >= x[-1]:
        return float(np.interp(D_over_t, x[-2:], y[-2:])) if len(x) >= 2 else float(y[-1])
    return float(np.interp(D_over_t, x, y))

def evaluate_shoe_capacity(depth_ft: float, spec: dict, internal_ppg: float, annulus_ppg: float,
                           api_table_df: pd.DataFrame, thread_reduction: float = 0.9,
                           corrosion_allowance: float = 0.0, biaxial_alpha: float = 0.5):
    """
    حساب السعات مع تأثير Biaxial (تخفيض Collapse بسبب إجهاد الشد المحوري).
    - biaxial_alpha: معامل تخفيض (0..1) يضرب الإجهاد المحوري ليعطي تأثير على psi.
    ملاحظة: النموذج مبسط للفحص السريع.
    """
    od = float(spec["OD_in"])
    t = float(spec["t_in"])
    # ID إن لم يتوفر، نقدرها من OD و t
    id_in = float(spec.get("ID_in", max(od - 2.0 * t, od - 2.0 * t)))
    weight_lbft = float(spec.get("Weight_lbft", 0.0))
    grade = spec.get("Grade", "P110")
    yield_psi = GRADE_YIELD.get(grade, 80000)

    design_internal_psi = ppg_to_psi(internal_ppg, depth_ft)
    design_external_psi = ppg_to_psi(annulus_ppg, depth_ft)

    P_burst = burst_capacity_barlow(od, t, yield_psi, thread_reduction=thread_reduction, corrosion_allowance=corrosion_allowance)
    P_collapse = collapse_capacity_from_api(od, t, grade, api_table_df)

    # حساب الإجهاد المحوري التقريبي:
    # نفترض أن وزن التغليف المؤثر = weight_lbft * depth_ft (تقريب: طول العمود فوق النقطة)
    axial_load_lb = weight_lbft * depth_ft  # lb
    # مساحة جدار الأنبوب (in^2) تقريبية: π/4*(Do^2 - Di^2)
    area_wall_in2 = max(1e-6, np.pi / 4.0 * (od**2 - id_in**2))
    axial_stress_psi = axial_load_lb / area_wall_in2  # psi

    # تطبيق تأثير biaxial: نخفض سعة الانهيار بمقدار alpha * axial_stress
    P_collapse_adj = max(0.0, P_collapse - biaxial_alpha * axial_stress_psi)

    burst_margin = P_burst / max(1e-6, design_internal_psi)
    collapse_margin = P_collapse_adj / max(1e-6, design_external_psi)

    return {
        "OD_in": od,
        "t_in": t,
        "ID_in": id_in,
        "Grade": grade,
        "Weight_lbft": weight_lbft,
        "Design Int (psi)": round(design_internal_psi, 2),
        "Design Ext (psi)": round(design_external_psi, 2),
        "Burst Cap (psi)": round(P_burst, 2),
        "Collapse Cap (psi)": round(P_collapse, 2),
        "Collapse Cap Adj (psi)": round(P_collapse_adj, 2),
        "Axial Stress (psi)": round(axial_stress_psi, 2),
        "Burst Margin": round(burst_margin, 2),
        "Collapse Margin": round(collapse_margin, 2),
    }

# -------------------------
# UI Components / مكونات الواجهة
# -------------------------
def api_table_uploader(default_path: str = DEFAULT_API_COLLAPSE_CSV):
    st.markdown("### رفع جدول منحنيات الانهيار API (اختياري)")
    uploaded_api = st.file_uploader("Upload api_collapse_table.csv", type="csv", key="api_upload")
    if uploaded_api is not None:
        try:
            df = pd.read_csv(uploaded_api)
            required = {"Grade","D_over_t","Collapse_psi"}
            if not required.issubset(set(df.columns)):
                st.error("الملف لا يحتوي الأعمدة المطلوبة: Grade, D_over_t, Collapse_psi")
                st.session_state["api_table"] = load_api_collapse_table(default_path)
            else:
                st.success("تم تحميل جدول API بنجاح.")
                st.session_state["api_table"] = df
        except Exception as e:
            st.error(f"خطأ بقراءة الملف: {e}")
            st.session_state["api_table"] = load_api_collapse_table(default_path)
    else:
        if "api_table" not in st.session_state:
            st.session_state["api_table"] = load_api_collapse_table(default_path)

def plot_mud_window(depths, pp_line, fg_line, design_pp, design_fg, shoes):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pp_line, y=depths, name="Pore Pressure", line=dict(color="red", dash="dash")))
    fig.add_trace(go.Scatter(x=design_pp, y=depths, name="Design PP", line=dict(color="red", width=3)))
    fig.add_trace(go.Scatter(x=fg_line, y=depths, name="Fracture Gradient", line=dict(color="blue", dash="dash")))
    fig.add_trace(go.Scatter(x=design_fg, y=depths, name="Design FG", line=dict(color="blue", width=3)))
    for shoe in shoes:
        fig.add_shape(type="line",
                      x0=min(pp_line.min(), design_pp.min()) - 1,
                      x1=max(fg_line.max(), design_fg.max()) + 1,
                      y0=shoe["Depth"], y1=shoe["Depth"],
                      line=dict(color="green", dash="dot"))
        fig.add_annotation(x=0.98, xref="paper", y=shoe["Depth"],
                           text=f"Shoe {shoe['Depth']} ft", showarrow=False, font=dict(color="green"),
                           bgcolor="rgba(255,255,255,0.6)")
    fig.update_layout(yaxis=dict(autorange="reversed"), height=600, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

def casing_design_ui(shoes: List[dict], default_specs_csv: str = DEFAULT_CASING_SPECS_CSV):
    st.markdown("---")
    st.subheader("🧰 تصميم التغليف — فحص سريع (Quick‑screen)")
    st.write("ملاحظة: الوحدات المستخدمة — الكثافة ppg، الضغوط psi (تحويل: psi = 0.052 * ppg * ft).")
    specs_df = load_casing_specs(default_specs_csv)
    st.write("**قائمة مواصفات التغليف المتاحة**")
    st.dataframe(specs_df, use_container_width=True)
    st.markdown("**إعدادات عامة**")
    internal_ppg = st.number_input("كثافة السائل داخل التغليف (ppg)", value=10.0, step=0.1, key="ui_internal_ppg")
    annulus_ppg = st.number_input("كثافة السائل في الحلق/الأنولس (ppg)", value=12.0, step=0.1, key="ui_annulus_ppg")
    corrosion_allowance = st.number_input("سماحة التآكل (in)", value=0.0, step=0.001, format="%.3f", key="ui_corrosion")
    thread_reduction = st.slider("نسبة خصم قوة الخيوط/الكوابل", 0.6, 1.0, 0.9, step=0.01, key="ui_thread_reduction")
    sf_burst = st.number_input("عامل أمان للـ Burst", value=1.25, step=0.05, key="ui_sf_burst")
    sf_collapse = st.number_input("عامل أمان للـ Collapse", value=1.25, step=0.05, key="ui_sf_collapse")
    biaxial_alpha = st.slider("Biaxial factor α (تأثير الإجهاد المحوري على Collapse)", 0.0, 1.0, 0.5, step=0.01, key="ui_biaxial_alpha")
    api_table_uploader()
    if not shoes:
        st.info("لا توجد أحذية (Shoes) لحسابها.")
        return None
    df_shoes = pd.DataFrame(shoes).sort_values("Depth").reset_index(drop=True)
    st.markdown("**تعيين مواصفة لكل Shoe**")
    selected_specs = []
    for i, row in df_shoes.iterrows():
        cols = st.columns([2,1,1,1])
        with cols[0]:
            st.markdown(f"**{row['Shoe']} — {int(row['Depth'])} ft**")
        with cols[1]:
            sel = st.selectbox(f"Spec for shoe_{i}", options=specs_df["Name"].tolist(), index=0, key=f"spec_{i}")
        with cols[2]:
            st.write(f"PP: **{row['PP_at_Shoe_ppg']} ppg**")
        with cols[3]:
            st.write(f"FG: **{row['FG_at_Shoe_ppg']} ppg**")
        selected_specs.append(sel)
    api_table = st.session_state.get("api_table")
    results = []
    for i, row in df_shoes.iterrows():
        spec_name = selected_specs[i]
        spec = specs_df[specs_df["Name"] == spec_name].iloc[0].to_dict()
        eval_res = evaluate_shoe_capacity(row["Depth"], spec, internal_ppg, annulus_ppg,
                                         api_table, thread_reduction, corrosion_allowance, biaxial_alpha)
        # حالة مع أيقونات
        status = "OK" if (eval_res["Burst Margin"] >= sf_burst and eval_res["Collapse Margin"] >= sf_collapse) else ("MARGINAL" if (eval_res["Burst Margin"] >= 1.0 and eval_res["Collapse Margin"] >= 1.0) else "FAIL")
        icon = "✅" if status == "OK" else ("⚠️" if status == "MARGINAL" else "❌")
        eval_res.update({"Shoe": row["Shoe"], "Depth (ft)": int(row["Depth"]), "Spec": spec_name, "Status": f"{icon} {status}"})
        results.append(eval_res)
    df_res = pd.DataFrame(results)
    def color_row(row):
        if "OK" in row["Status"]:
            return ['background-color: #d4f7d4']*len(row)
        if "MARGINAL" in row["Status"]:
            return ['background-color: #fff4cc']*len(row)
        return ['background-color: #ffd6d6']*len(row)
    st.markdown("**نتائج الفحص السريع لكل Shoe**")
    st.dataframe(df_res.style.apply(color_row, axis=1), use_container_width=True)
    csv = df_res.to_csv(index=False).encode('utf-8')
    st.download_button("تنزيل نتائج الفحص (CSV)", data=csv, file_name="casing_quickscreen_results.csv", mime="text/csv")
    return df_res

# -------------------------
# Main app logic / المنطق الرئيسي
# -------------------------
def main():
    st.set_page_config(page_title="PetroScience | Integrated Well Design", layout="wide")
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] { direction: rtl; }
        .stButton>button { background-color: #007bff; color: white; }
        .sidebar .css-1d391kg { direction: ltr; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    # Sidebar
    st.sidebar.image("https://media.licdn.com/dms/image/v2/D5603AQGFR4yZ0Xbu8g/profile-displayphoto-scale_400_400/B56Zxrp.xPKgAg-/0/1771332696780?e=1777507200&v=beta&t=0LZ-kUXxl_TOU2_ffg2dE4t64nYzPjqV3cPI7mYtk-g", use_container_width=True)
    st.sidebar.markdown("---")
    col_side1, col_side2 = st.sidebar.columns([1, 3])
    with col_side1:
        st.image("https://media.licdn.com/dms/image/v2/D4D03AQH_gUWhtKDArA/profile-displayphoto-scale_400_400/B4DZxtywF.HwAg-/0/1771368594755?e=1777507200&v=beta&t=g_y44x_Or2BmrCpX0nSWL655u-eWVuTEmocGOhhImPs", width=60)
    with col_side2:
        st.write("### المهندس عمار أسعد")
        st.write("Founder of PetroScience")
    st.sidebar.markdown("---")
    st.sidebar.title("📩 تواصل معي")
    st.sidebar.markdown(f'[![LinkedIn](https://img.shields.io/badge/LinkedIn-Profile-blue?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/ammar-asaad/)')
    st.sidebar.write("📧: ammarasaad727@gmail.com")
    # Main UI
    st.title("🛢️ Advanced Well Design & Casing Selection")
    st.write("تطوير: المهندس عمار أسعد - منصة PetroScience")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.header("⚙️ 1. Input Data")
        data_source = st.radio("اختر مصدر البيانات:", ("Manual Sliders", "Upload Excel/CSV"))
        df_input = None
        depths = None
        pp_line = None
        fg_line = None
        max_depth = None
        if data_source == "Upload Excel/CSV":
            uploaded_file = st.file_uploader("Upload Pressure Profile (xlsx or csv)", type=["xlsx", "csv"])
            if uploaded_file is not None:
                try:
                    if uploaded_file.name.endswith(".xlsx"):
                        df_input = pd.read_excel(uploaded_file)
                    else:
                        df_input = pd.read_csv(uploaded_file)
                    st.success("✅ File loaded!")
                    depth_col = st.selectbox("Depth Column", df_input.columns)
                    pp_col = st.selectbox("Pore Pressure Column", df_input.columns)
                    fg_col = st.selectbox("Fracture Gradient Column", df_input.columns)
                    # تنظيف البيانات المفقودة قبل الحساب
                    df_input = df_input.dropna(subset=[depth_col, pp_col, fg_col])
                    depths = df_input[depth_col].astype(float).values
                    pp_line = df_input[pp_col].astype(float).values
                    fg_line = df_input[fg_col].astype(float).values
                    sort_idx = np.argsort(depths)
                    depths = depths[sort_idx]
                    pp_line = pp_line[sort_idx]
                    fg_line = fg_line[sort_idx]
                    max_depth = int(np.nanmax(depths))
                except Exception as e:
                    st.error(f"Error loading file: {e}")
                    st.warning("سيتم التحويل إلى المدخلات اليدوية.")
                    data_source = "Manual Sliders"
        if data_source == "Manual Sliders":
            max_depth = st.number_input("Max Depth (TVD) - ft", value=12000, step=500)
            surface_pp = st.number_input("Surface Pore Pressure (ppg)", value=8.33, step=0.01)
            bottom_pp = st.slider("Bottom Hole PP (ppg)", 8.0, 18.0, 12.5)
            bottom_fg = st.slider("Bottom Hole FG (ppg)", 10.0, 22.0, 17.0)
            depths = np.linspace(0, max_depth, 200)
            pp_line = np.linspace(surface_pp, bottom_pp, depths.size)
            fg_line = np.linspace(11.0, bottom_fg, depths.size)
        st.markdown("---")
        st.header("🛡️ Safety Margins")
        trip_margin = st.slider("Trip Margin (ppg)", 0.0, 1.0, 0.5, step=0.01)
        kick_margin = st.slider("Kick Margin (ppg)", 0.0, 1.0, 0.5, step=0.01)
    if depths is None or pp_line is None or fg_line is None:
        st.error("لا توجد بيانات كافية للرسم. الرجاء رفع ملف صالح أو استخدام المدخلات اليدوية.")
        st.stop()
    design_pp = pp_line + trip_margin
    design_fg = fg_line - kick_margin
    shoes = []
    current_depth = float(max_depth)
    max_iters = 40
    iters = 0
    # نهاية الحلقة الآن تعتمد على أول عمق في بيانات المستخدم depths[0]
    min_depth_limit = float(depths[0]) if depths is not None and len(depths) > 0 else 0.0
    while current_depth > min_depth_limit and iters < max_iters:
        target_pp = float(np.interp(current_depth, depths, design_pp))
        idx = np.where(design_fg >= target_pp)[0]
        if len(idx) == 0:
            break
        shoe_depth = float(depths[idx[0]])
        if shoe_depth >= current_depth:
            break
        if (current_depth - shoe_depth) < 100:
            break
        pp_at_shoe = float(np.interp(shoe_depth, depths, pp_line))
        fg_at_shoe = float(np.interp(shoe_depth, depths, fg_line))
        design_pp_at_shoe = float(np.interp(shoe_depth, depths, design_pp))
        design_fg_at_shoe = float(np.interp(shoe_depth, depths, design_fg))
        shoes.append({
            "Shoe": f"Casing @ {int(shoe_depth)} ft",
            "Depth": int(shoe_depth),
            "PP_at_Shoe_ppg": round(pp_at_shoe, 3),
            "FG_at_Shoe_ppg": round(fg_at_shoe, 3),
            "Design_PP_ppg": round(design_pp_at_shoe, 3),
            "Design_FG_ppg": round(design_fg_at_shoe, 3),
        })
        current_depth = shoe_depth
        iters += 1
    if iters >= max_iters:
        st.warning("تم الوصول إلى حد التكرار أثناء حساب Shoes. تحقق من قيم gradients وهوامش الأمان.")
    shoes = sorted(shoes, key=lambda s: s["Depth"])
    with col2:
        st.header("📊 2. Operational Mud Window")
        plot_mud_window(depths, pp_line, fg_line, design_pp, design_fg, shoes)
    st.markdown("---")
    st.subheader("🏗️ Advanced Wellbore Schematic (Detailed)")
    detailed_schematic = go.Figure()
    detailed_schematic.update_layout(yaxis=dict(autorange="reversed", title="Depth (ft)"),
                                     xaxis=dict(showticklabels=False), height=600, template="plotly_white")
    detailed_schematic.add_shape(type="line", x0=-1.1, y0=0, x1=1.1, y1=0, line=dict(color="black", width=3))
    casing_colors = ["RoyalBlue", "DarkRed", "DarkGreen", "DarkOrange", "Purple"]
    for i, shoe in enumerate(shoes):
        width = max(0.08, 0.5 - i * 0.08)
        hole_width = width + 0.08
        color = casing_colors[i % len(casing_colors)]
        y0 = 0 if i == 0 else shoes[i - 1]["Depth"]
        y1 = shoe["Depth"]
        detailed_schematic.add_shape(type="rect", x0=-hole_width, y0=y0, x1=hole_width, y1=y1,
                                    line=dict(color="rgba(100,100,100,0.5)", width=2, dash="dash"),
                                    fillcolor="rgba(240,240,240,0.4)")
        detailed_schematic.add_shape(type="line", x0=-width, y0=y0, x1=-width, y1=y1, line=dict(color=color, width=3))
        detailed_schematic.add_shape(type="line", x0=width, y0=y0, x1=width, y1=y1, line=dict(color=color, width=3))
        delta = min(40, max(10, (y1 - y0) * 0.05))
        tri_y_top = y1
        tri_y_inner = y1 - delta
        detailed_schematic.add_trace(go.Scatter(x=[-width - 0.05, -width, width, width + 0.05],
                                                y=[tri_y_top, tri_y_inner, tri_y_inner, tri_y_top],
                                                fill="toself", fillcolor=color, line=dict(color=color, width=1),
                                                mode="lines", showlegend=False, hoverinfo="skip"))
        detailed_schematic.add_annotation(x=width + 0.25, y=y1,
                                          text=f"{shoe['Shoe']}<br>PP: {shoe['PP_at_Shoe_ppg']} ppg<br>FG: {shoe['FG_at_Shoe_ppg']} ppg",
                                          showarrow=True, arrowhead=2, ax=40, ay=0, font=dict(color=color, size=11),
                                          bgcolor="rgba(255,255,255,0.6)")
    st.plotly_chart(detailed_schematic, use_container_width=True)
    st.markdown("---")
    st.subheader("📋 Casing Shoes Table (تفاصيل)")
    if shoes:
        df_shoes = pd.DataFrame(shoes)
        df_shoes = df_shoes[["Shoe", "Depth", "PP_at_Shoe_ppg", "FG_at_Shoe_ppg", "Design_PP_ppg", "Design_FG_ppg"]]
        df_shoes.columns = ["Shoe", "Depth (ft)", "PP at Shoe (ppg)", "FG at Shoe (ppg)", "Design PP (ppg)", "Design FG (ppg)"]
        st.dataframe(df_shoes, use_container_width=True)
    else:
        st.info("لم يتم العثور على أي Casing Shoes بناءً على المدخلات الحالية.")
    # استدعاء واجهة تصميم التغليف
    casing_design_ui(shoes, default_specs_csv=DEFAULT_CASING_SPECS_CSV)

if __name__ == "__main__":
    main()
