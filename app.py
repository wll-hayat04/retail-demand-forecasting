"""Demand Intelligence — interactive post-internship presentation app."""
from __future__ import annotations
import io
import studio
import html
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from app_visuals import banner, horizon_ribbon, split_race
from app_core import ROOT, RESULTS, BASELINE, CORE_MODELS, read_result, final_results, selected_results, load_daily, historical_backtest, future_forecast

st.set_page_config(page_title="Demand Intelligence | Retail Analytics", page_icon="📈", layout="wide", initial_sidebar_state="auto")
st.markdown("<style>"+(ROOT/"app_assets"/"style.css").read_text(encoding="utf-8")+"</style>",unsafe_allow_html=True)
TEAL="#0FA882"; NAVY="#121A4A"; BLUE="#2F45E0"; ORANGE="#FF5C46"; GRAY="#AEB6DC"; YELLOW="#E9AE00"
PALETTE = [BLUE, ORANGE, TEAL, YELLOW, "#8A63E8"]
NAV = ["Overview","Data Explorer","Forecast Lab","Model Benchmark","Validation","Uncertainty"]

@st.cache_data
def table(name): return read_result(name)
@st.cache_data
def archived(): return final_results()
def uploaded_data(raw): return load_daily(io.BytesIO(raw))
@st.cache_data
def local_data(path, modified): return load_daily(path)
def esc(v): return html.escape(str(v))
def pct(x): return f"{float(x):.1f}%" if pd.notna(x) else "—"
def number(x): return f"{float(x):,.1f}" if pd.notna(x) else "—"
def fmt(x,metric): return pct(x) if "WAPE" in metric else number(x)
def source(name): st.caption("Source · "+name+" · original internship archive")
def jump(page): st.session_state["navigation"]=page
def plot(fig,height=310,key=None):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=12,r=15,t=34,b=24),font=dict(family="Instrument Sans, Arial",size=12,color=NAVY),transition=dict(duration=450),barcornerradius=8,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",legend=dict(orientation="h",y=1.13,x=0,font=dict(size=11)),hoverlabel=dict(bgcolor=NAVY,font_color="white"),colorway=PALETTE)
    fig.update_xaxes(showgrid=False,automargin=True,linecolor="#DDE2FA")
    fig.update_yaxes(gridcolor="#E3E7FA",automargin=True,zerolinecolor="#DDE2FA")
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"responsive":True},key=key)
def bar(df,x,y,color=None, horizontal=False,**args):
    return px.bar(df,x=x,y=y,color=color,orientation="h" if horizontal else "v",color_discrete_sequence=PALETTE,**args)
def line(df,x,y,**args):
    return px.line(df,x=x,y=y,color_discrete_sequence=PALETTE,**args)
def download(df,name,label="Download results"):
    st.download_button(label,df.to_csv(index=False).encode("utf-8"),file_name=name,mime="text/csv")
def kpi(label,value,note,tone=""):
    st.markdown(f'<div class="kpi {esc(tone)} {"compact" if len(str(value)) > 17 else ""}"><span>{esc(label)}</span><strong>{esc(value)}</strong><small>{esc(note)}</small></div>',unsafe_allow_html=True)
def insight(message,warn=False):
    st.markdown(f'<div class="insight {"warn" if warn else ""}">{esc(message)}</div>',unsafe_allow_html=True)
def header():
    st.markdown(banner(page,"Live data connected" if daily is not None else "Research archive"),unsafe_allow_html=True)
def section(title,desc=None):
    st.subheader(title)
    if desc: st.markdown(f'<div class="sectionhint">{esc(desc)}</div>',unsafe_allow_html=True)
def window_diagram(x,y):
    st.markdown(horizon_ribbon(x,y),unsafe_allow_html=True)

d=archived();sel=selected_results(d);categories=sorted(d.Category.unique())
summary=table("split_comparison_final_summary.csv")
purged=summary[summary.split_strategy.eq("purged_chronological")].iloc[0]
random=summary[summary.split_strategy.eq("random_standard")].iloc[0]
base=d[d.Model.eq(BASELINE)].set_index("Category")["Test WAPE (%)"]
profile=sel.copy()
profile["Baseline WAPE (%)"]=profile.Category.map(base)
profile["Improvement (pp)"]=profile["Baseline WAPE (%)"]-profile["Test WAPE (%)"]
profile["Outcome"]=np.select([profile["Improvement (pp)"]>1e-9,profile["Improvement (pp)"] < -1e-9],["Better","Worse"],default="Equal")
profile["Forecast error band"]=pd.cut(profile["Test WAPE (%)"],[-np.inf,20,40,np.inf],labels=["≤20%","20–40%",">40%"])
grid=table("xy_grid_models.csv")
gsummary=table("xy_grid_summary.csv")

# Navigation on top; the data source stays in the sidebar.
st.markdown('<div class="brand">Demand Intelligence<small>Hayat Waldi, Miningful internship</small></div>',unsafe_allow_html=True)
tools=st.columns([1,1,2])
night=tools[1].toggle("Dark canvas")
if night:
    st.markdown("""<style>
    [data-testid="stAppViewContainer"]{background:#101637}
    .block-container{background:#e6eaff;border:12px solid #101637;border-radius:36px}
    .st-key-navigation [role="radiogroup"]{background:#19234c}
    .st-key-navigation label p{color:white!important}
    .st-key-navigation label:hover,.st-key-navigation label:has(input:checked){background:#2F45E0}
    .brand{color:#19234c}
    </style>""",unsafe_allow_html=True)
present=tools[0].toggle("Presentation mode",help="Hide the data sidebar and enlarge headings. Use F11 for fullscreen.")
if present:
    st.markdown('<style>[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none!important}.block-container{max-width:1500px}.kpi strong{font-size:2rem}.banner p{font-size:19px}</style>',unsafe_allow_html=True)
page=st.radio("Navigation",NAV,key="navigation",horizontal=True,label_visibility="collapsed")
st.sidebar.subheader("Data source")
upload=st.sidebar.file_uploader("Cleaned daily sales CSV",type=["csv"],help="Required: Date, Category, Quantity. One row per category per day.")
daily=None
try:
    default=ROOT/"data"/"processed"/"daily_category_sales_clean.csv"
    if upload: daily=uploaded_data(upload.getvalue())
    elif default.exists(): daily=local_data(str(default),default.stat().st_mtime)
except Exception as e: st.sidebar.error(str(e))
if daily is not None:
    st.sidebar.success(f"Live data connected: {daily.Category.nunique()} categories, {len(daily):,} daily rows")
else:
    st.sidebar.info("Archive mode: 54 categories, 9 horizon scenarios. Import a CSV to run new forecasts.")

if page=="Overview":
    header()
    if present:
        st.info("Switch from Random split to Purged split and follow a category. Compare the test periods as well as the overlap.")
    pairs=table("split_comparison_final_models.csv")
    pairs=pairs[pairs.selected.astype(str).str.lower().eq("true")].pivot(index="Category",columns="split_strategy",values="Test WAPE (%)")
    pairs=pairs[["random_standard","purged_chronological"]].dropna().round(2)
    components.html(split_race([[str(i),float(a),float(b)] for i,a,b in pairs.itertuples()]),height=440)
    st.caption("The two protocols also test different dates, so the gap is not caused by leakage alone.")
    c=st.columns(4)
    with c[0]: kpi("Purged median WAPE",pct(purged.selected_median_wape),f"Baseline: {pct(purged.baseline_median_wape)}","blue")
    with c[1]: kpi("Target overlap","0%","Purged chronological split","teal")
    with c[2]: kpi("Positive test R²","2 / 54","Selected models, final split","gold")
    with c[3]: kpi("History","374 days","Dec 2010 to Dec 2011")
    a,b=st.columns([1.25,1])
    with a:
        with st.container(border=True):
            section("Evaluation changes the answer","Same model family, different holdout protocols")
            cp=pd.DataFrame({"Protocol":["Random split","Purged split"],"Selected model":[random.selected_median_wape,purged.selected_median_wape],"Naive baseline":[random.baseline_median_wape,purged.baseline_median_wape]}).melt("Protocol",var_name="Forecast",value_name="Median WAPE (%)")
            fig=bar(cp,"Protocol","Median WAPE (%)","Forecast",barmode="group",text_auto=".1f")
            fig.update_traces(marker_line_width=0,textposition="outside")
            plot(fig,285,key="overview_protocol")
    with b:
        with st.container(border=True):
            section("Model vs naive baseline","54 category-level outcomes on the final test split")
            counts=profile.Outcome.value_counts().reindex(["Better","Equal","Worse"]).fillna(0).reset_index()
            counts.columns=["Outcome","Categories"]
            fig=px.pie(counts,names="Outcome",values="Categories",hole=.70,color="Outcome",color_discrete_map={"Better":TEAL,"Equal":GRAY,"Worse":ORANGE})
            fig.update_traces(textinfo="label+value",textposition="outside",sort=False)
            fig.add_annotation(text="<b>54</b><br>categories",x=.5,y=.5,showarrow=False,font=dict(size=17,color=NAVY))
            plot(fig,285,key="overview_outcomes")
    with st.container(border=True):
        section("Category performance radar","Select a view and inspect the actual selected-model WAPE")
        controls=st.columns([1,1])
        order=controls[0].segmented_control("Rank by",["Lowest WAPE","Highest WAPE"],default="Lowest WAPE",label_visibility="collapsed")
        n=controls[1].slider("Categories to display",5,20,8,key="overview_n")
        ranked=profile.sort_values("Test WAPE (%)",ascending=(order!="Highest WAPE")).head(n).sort_values("Test WAPE (%)")
        fig=bar(ranked,"Test WAPE (%)","Category","Outcome",horizontal=True,color_discrete_map={"Better":TEAL,"Equal":GRAY,"Worse":ORANGE},hover_data=["Model","Baseline WAPE (%)","Improvement (pp)"])
        fig.update_layout(legend_title=None)
        plot(fig,max(260,n*31),key="overview_categories")
    p,q,r=st.columns(3)
    p.button("Explore categories",on_click=jump,args=("Data Explorer",),width="stretch")
    q.button("Open forecast lab",on_click=jump,args=("Forecast Lab",),width="stretch",type="primary")
    r.button("Review validation",on_click=jump,args=("Validation",),width="stretch")
    source("split_comparison_final_summary.csv · purged_chronological_54_models.csv")

elif page=="Data Explorer":
    header()
    with st.container(border=True):
        filters=st.columns([1.4,1,1])
        search=filters[0].text_input("Find a category",placeholder="e.g. Jewellery, Cake, Christmas").strip()
        outcome=filters[1].selectbox("Against baseline",["All","Better","Equal","Worse"])
        band=filters[2].selectbox("Test WAPE band",["All","≤20%","20–40%",">40%"])
        a=profile.copy()
        if search: a=a[a.Category.str.contains(search,case=False,regex=False)]
        if outcome!="All": a=a[a.Outcome.eq(outcome)]
        if band!="All": a=a[a["Forecast error band"].eq(band)]
        st.caption(f"{len(a)} matching categories of 54")
        if a.empty: st.info("No category matches the filters.")
        else:
            c=st.selectbox("Inspect category",sorted(a.Category.unique()),key="category_detail")
            row=a[a.Category.eq(c)].iloc[0]
            col=st.columns(4)
            with col[0]: kpi("Validation-selected model",row.Model,"Original protocol")
            with col[1]: kpi("Test WAPE",pct(row["Test WAPE (%)"]),"Selected model","teal")
            with col[2]: kpi("Baseline WAPE",pct(row["Baseline WAPE (%)"]),"Naive forecast","blue")
            with col[3]: kpi("Improvement",f'{row["Improvement (pp)"]:+.1f} pp',"Positive means lower error","gold")
            cdf=d[d.Category.eq(c)]
            section("Forecast Insights")
            insight(studio.diagnosis(row))
            st.download_button("Download category report · PDF",studio.report(row,cdf),file_name="category_report.pdf",mime="application/pdf")
            graph=cdf.melt(id_vars=["Model"],value_vars=["Validation WAPE (%)","Test WAPE (%)"],var_name="Evaluation",value_name="WAPE (%)")
            left,right=st.columns([1.3,1])
            with left:
                section("Model performance")
                plot(bar(graph,"Model","WAPE (%)","Evaluation",barmode="group"),310,key="category_models")
            with right:
                section("Error profile")
                metrics=cdf[["Model","Test MAE","Test RMSE","Test R2","Test Bias"]]
                st.dataframe(metrics,hide_index=True,width="stretch",height=250)
                insight("Model selection is based on validation WAPE, not hindsight on the test set.")
            with st.expander("Matching category results"):
                st.dataframe(a[["Category","Model","Test WAPE (%)","Baseline WAPE (%)","Improvement (pp)","Outcome"]],hide_index=True,width="stretch")
                download(a,"filtered_categories.csv")
    if daily is not None:
        with st.container(border=True):
            section("Daily sales explorer","Actual uploaded observations — not generated data")
            category=st.selectbox("Daily series",sorted(daily.Category.unique()),key="daily_series")
            tmp=daily[daily.Category.eq(category)].sort_values("Date").copy()
            min_date,max_date=tmp.Date.min().date(),tmp.Date.max().date()
            dates=st.date_input("Date range",(min_date,max_date),min_value=min_date,max_value=max_date,key=f"dates_{category}")
            if len(dates)==2:
                tmp=tmp[tmp.Date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))]
            if tmp.empty: st.info("No observations selected.")
            else:
                window=st.slider("Smoothing window (days)",1,28,7)
                tmp["Moving average"]=tmp.Quantity.rolling(window,min_periods=1).mean()
                k=st.columns(3)
                with k[0]: kpi("Total sales",f"{tmp.Quantity.sum():,.0f}","Observed units")
                with k[1]: kpi("Mean daily sales",number(tmp.Quantity.mean()),"Units per day","teal")
                with k[2]: kpi("Zero-demand days",str(int(tmp.Quantity.eq(0).sum())),"Selected period","blue")
                plot(line(tmp,"Date",["Quantity","Moving average"],labels={"variable":"Series","value":"Units"}),350,key="daily_chart")
                download(tmp,"daily_category.csv")
    else:
        insight("Import your cleaned daily sales CSV in the sidebar to unlock historical sales charts, dates, moving averages and demand-volume statistics.")
    with st.container(border=True):
        section("Data quality audit","Cancellation matching directly from the archived audit")
        audit=table("cancellation_matching_audit.csv");counts=audit.status.value_counts().rename_axis("Status").reset_index(name="Transactions")
        k=st.columns([1,2])
        with k[0]:
            kpi("Audited cancellations",f"{len(audit):,}","Original cancellation rows")
            st.caption("Unmatched cancellations may involve an earlier purchase or partial cancellation.")
        with k[1]: plot(bar(counts,"Status","Transactions","Status",text_auto=True),230,key="audit_chart")
    source("purged_chronological_54_models.csv · cancellation_matching_audit.csv")

elif page=="Forecast Lab":
    header()
    modes=["Archived scenarios"]+(["Live forecast"] if daily is not None else [])
    mode=st.segmented_control("Workspace mode",modes,default=modes[0])
    if mode!="Live forecast":
        with st.container(border=True):
            section("Configure the scenario")
            controls=st.columns([1.45,1,1])
            c=controls[0].selectbox("Scope",["All 54 categories"]+categories)
            x=controls[1].select_slider("Forecast window X (days)",options=[7,14,28],value=7)
            y=controls[2].select_slider("Lead time Y (days)",options=[1,7,14],value=7)
            window_diagram(x,y)
            cut=grid[(grid.X==x)&(grid.Y==y)&((grid.Category==c) if c!="All 54 categories" else True)].copy()
            pick=cut[cut.selected.astype(str).str.lower().eq("true")]
            baseline=cut[cut.Model.str.contains("Baseline")]
            v=pick["Test WAPE (%)"].median(); b=baseline["Test WAPE (%)"].median()
            k=st.columns(4)
            with k[0]: kpi("Selected model WAPE",pct(v),"Median across scope" if c=="All 54 categories" else str(pick.Model.iloc[0]),"teal")
            with k[1]: kpi("Baseline WAPE",pct(b),"Same X and Y","blue")
            with k[2]: kpi("Difference",f"{b-v:+.1f} pp","Positive means lower error","gold")
            with k[3]: kpi("Test reference days",str(int(cut.n_test.iloc[0])),"Rows per category in archive")
        with st.container(border=True):
            section("Compare two lead times",f"Fixed window of {x} days · {c}")
            alt=st.radio("Second lead time (days)",[i for i in [1,7,14] if i!=y],horizontal=True)
            other=grid[(grid.X==x)&(grid.Y==alt)]
            if c!="All 54 categories": other=other[other.Category==c]
            other=other[other.selected.astype(str).str.lower().eq("true")]
            z=other["Test WAPE (%)"].median()
            comparison=pd.DataFrame({"Lead time":[f"Y = {y}",f"Y = {alt}"],"Selected test WAPE (%)":[v,z],"Test reference days":[int(cut.n_test.iloc[0]),int(other.n_test.iloc[0])]})
            st.dataframe(comparison,hide_index=True,width="stretch")
            insight(f"Moving from {y} to {alt} days changes test WAPE by {z-v:+.2f} percentage points. The test dates can differ between scenarios.")
        left,right=st.columns([1.1,1])
        with left:
            with st.container(border=True):
                section("Scenario benchmark","WAPE for each model in the selected scenario")
                a=cut.groupby("Model",as_index=False)["Test WAPE (%)"].median().sort_values("Test WAPE (%)",ascending=False)
                plot(bar(a,"Test WAPE (%)","Model",horizontal=True,text_auto=".1f"),300,key="scenario_benchmark")
        with right:
            with st.container(border=True):
                section("Lead-time sensitivity",f"Same forecast window X = {x} days")
                a=grid[(grid.X==x)&((grid.Category==c) if c!="All 54 categories" else True)]
                folds=pd.concat([
                    a[a.selected.astype(str).str.lower().eq("true")].groupby("Y",as_index=False)["Test WAPE (%)"].median().assign(Forecast="Selected"),
                    a[a.Model.str.contains("Baseline")].groupby("Y",as_index=False)["Test WAPE (%)"].median().assign(Forecast="Baseline")])
                plot(px.line(folds,x="Y",y="Test WAPE (%)",color="Forecast",markers=True,color_discrete_sequence=PALETTE),300,key="scenario_lead")
        with st.container(border=True):
            section("Horizon map","Explore the nine archived X/Y scenarios. Compare models only within the same target definition.")
            scope=grid[grid.selected.astype(str).str.lower().eq("true")]
            if c!="All 54 categories": scope=scope[scope.Category.eq(c)]
            h=scope.pivot_table(index="X",columns="Y",values="Test WAPE (%)",aggfunc="median").sort_index()
            fig=px.imshow(h,text_auto=".1f",color_continuous_scale=["#D9F5EC","#0FA882","#FFC933","#FF5C46"],labels={"x":"Lead time Y (days)","y":"Forecast window X (days)","color":"WAPE (%)"},aspect="auto")
            plot(fig,260,key="scenario_heatmap")
            insight("Longer X changes the cumulative demand target and its denominator. Lower WAPE at X=28 is not automatically better than X=7.",warn=True)
            with st.expander("Download the selected scenario"):
                st.dataframe(cut,hide_index=True,width="stretch");download(cut,"archived_scenario.csv")
        if daily is None: insight("Live prediction is locked until the cleaned CSV is imported. No synthetic sales or fabricated forecasts are shown.")
        source("xy_grid_models.csv")
    else:
        with st.container(border=True):
            section("Configure a new forecast","The original models, past-only features and purged chronological protocol.")
            with st.form("forecast_settings"):
                c=st.selectbox("Category",sorted(daily.Category.unique()),key="livecat")
                col=st.columns(2);x=col[0].selectbox("Forecast window X (days)",[7,14,28]);y=col[1].selectbox("Lead time Y (days)",[1,3,7,14],index=2)
                models=st.multiselect("Models to evaluate",CORE_MODELS+["LightGBM"],default=[BASELINE,"Random Forest"])
                submit=st.form_submit_button("Run purged backtest",type="primary",width="stretch")
            window_diagram(x,y)
        fingerprint=hash(pd.util.hash_pandas_object(daily,index=True).values.tobytes())
        if submit:
            st.session_state.pop("live_result",None);st.session_state.pop("future_result",None)
            if not models: st.error("Select at least one model.")
            else:
                try:
                    with st.spinner("Building causal features and fitting models…"): scores,curves,overlap,winner,failures=historical_backtest(daily,c,x,y,models)
                    st.session_state["live_result"]=(c,x,y,scores,curves,overlap,winner,failures,fingerprint)
                except Exception as e: st.error(str(e))
        result=st.session_state.get("live_result")
        if result and result[-1]==fingerprint:
            c,x,y,scores,curves,overlap,winner,failures,_=result
            with st.container(border=True):
                section(f"New backtest · {c}",f"Forecast window X={x} days, lead time Y={y} days")
                best=scores[scores.Model.eq(winner)].iloc[0]
                k=st.columns(3)
                with k[0]: kpi("Validation winner",winner,"Chosen before test")
                with k[1]: kpi("Test WAPE",pct(best["Test WAPE (%)"]),"New holdout score","teal")
                with k[2]: kpi("Test MAE",number(best["Test MAE"]),"Cumulative units","blue")
                if failures: st.warning("Models unavailable or failed: "+", ".join(failures))
                chosen=st.multiselect("Prediction curves",[i for i in curves.columns if i not in ["Actual","Reference date"]],default=[winner],key="live_curves")
                plot(line(curves,"Reference date",["Actual"]+chosen,labels={"value":"Cumulative units","variable":"Series"}),380,key="live_predictions")
                st.dataframe(scores,hide_index=True,width="stretch")
                with st.expander("Target-window audit"): st.dataframe(overlap,hide_index=True,width="stretch")
                download(curves,"new_backtest_predictions.csv")
            with st.container(border=True):
                section("Predict the next unknown demand window","Refit the validation-selected model using all fully observed historical targets.")
                if st.button("Generate future forecast",type="primary"):
                    try:
                        with st.spinner("Refitting on available history…"): f=future_forecast(daily,c,x,y,winner)
                        st.session_state["future_result"]=(f,c,x,y,winner,fingerprint)
                    except Exception as e: st.error(str(e))
                saved=st.session_state.get("future_result")
                if saved and saved[1:]==(c,x,y,winner,fingerprint):
                    f=saved[0];a,b=st.columns(2)
                    with a:kpi("Predicted cumulative units",f'{f["units"]:,.0f}',f'{f["model"]} · {f["training_rows"]} training rows',"teal")
                    with b:kpi("Forecast dates",f'{f["start"]:%d %b} – {f["end"]:%d %b}',f'Reference date: {f["origin"]:%d %b %Y}',"blue")
                    download(pd.DataFrame([f]),"future_forecast.csv","Download forecast")
                    insight("This is a new forecast, not an observed result. No future accuracy metric is available. Original holiday dates only cover the internship dataset period.",warn=True)

elif page=="Model Benchmark":
    header()
    tab1,duel,tab2=st.tabs(["Final model benchmark","Model Battle","Exploratory TabFM"])
    with tab1:
        metrics=["Test WAPE (%)","Test MAE","Test RMSE","Test R2","Test Bias"]
        with st.container(border=True):
            f=st.columns([1.5,1])
            chosen=f[0].multiselect("Models",list(d.Model.unique()),default=list(d.Model.unique()))
            metric=f[1].selectbox("Test metric",metrics)
            scope=st.multiselect("Categories (empty = all)",categories,default=[])
            a=d[d.Model.isin(chosen)&(d.Category.isin(scope) if scope else True)]
            if a.empty: st.info("Select at least one model.")
            else:
                agg=a.groupby("Model",as_index=False)[metric].median()
                if metric=="Test Bias": agg=agg.assign(rank=agg[metric].abs()).sort_values("rank")
                else: agg=agg.sort_values(metric,ascending=metric!="Test R2")
                k=st.columns(min(len(agg),4))
                for col,(_,row) in zip(k,agg.iterrows()):
                    with col:kpi(row.Model,fmt(row[metric],metric),f"Median · {a.Category.nunique()} categories","teal")
                l,r=st.columns([1,1.1])
                with l:
                    section("Median comparison")
                    plot(bar(agg.sort_values(metric),metric,"Model",horizontal=True,text_auto=".2f"),320,key="benchmark_median")
                with r:
                    section("Spread across categories")
                    fig=px.box(a,x="Model",y=metric,color="Model",points="outliers",color_discrete_sequence=PALETTE)
                    fig.update_layout(showlegend=False)
                    plot(fig,320,key="benchmark_box")
                st.caption("Lower WAPE, MAE and RMSE are better; higher R² is better; signed bias is best near zero. Medians across categories are not pooled errors.")
                with st.expander("Detailed test results"):
                    st.dataframe(a[["Category","Model","Validation WAPE (%)","Test WAPE (%)","Test MAE","Test RMSE","Test R2","Test Bias","selected_on_validation"]],hide_index=True,width="stretch")
                    download(a,"benchmark_filtered.csv")
        source("purged_chronological_54_models.csv")
    with duel: studio.battle(d)
    with tab2:
        insight("The TabFM study used demand-stratified splits with overlapping target windows. Treat these results as exploratory, not prospective performance guarantees.",warn=True)
        t=table("tabfm_comparison_summary.csv"); c=st.selectbox("Exploratory category",sorted(t.Category.unique()))
        t=t[t.Category.eq(c)].sort_values("wape_mean")
        with st.container(border=True):
            section("Tabular foundation model comparison","Mean WAPE and standard deviation across repeated legacy splits")
            fig=px.bar(t,x="Model",y="wape_mean",error_y="wape_std",color="Model",color_discrete_sequence=PALETTE,labels={"wape_mean":"Mean WAPE (%)"})
            fig.update_layout(showlegend=False)
            plot(fig,350,key="tabfm_benchmark")
            st.dataframe(t[["Model","wape_mean","wape_std","r2_mean","win_rate"]],hide_index=True,width="stretch")
        source("tabfm_comparison_summary.csv")

elif page=="Validation":
    header()
    k=st.columns(4)
    with k[0]:kpi("Random overlap","100%","Overlapping target windows","gold")
    with k[1]:kpi("Purged overlap","0%","Final chronological split","teal")
    with k[2]:kpi("Random WAPE",pct(random.selected_median_wape),"Optimistic protocol","gold")
    with k[3]:kpi("Purged WAPE",pct(purged.selected_median_wape),"Final protocol","blue")
    with st.container(border=True):
        studio.overlap_demo()
    with st.container(border=True):
        section("Compare protocols")
        m=table("split_comparison_final_models.csv")
        model=st.selectbox("Forecast to compare",["Validation-selected"]+list(d.Model.unique()))
        if model=="Validation-selected": a=m[m.selected.astype(str).str.lower().eq("true")]
        else:a=m[m.Model.eq(model)]
        p=a.pivot(index="Category",columns="split_strategy",values="Test WAPE (%)").reset_index()
        p["Difference (purged − random)"]=p.purged_chronological-p.random_standard
        p["Change"]=np.where(p["Difference (purged − random)"]>=0,"Higher or equal WAPE","Lower WAPE")
        fig=px.scatter(p,x="random_standard",y="purged_chronological",color="Change",hover_name="Category",hover_data=["Difference (purged − random)"],color_discrete_map={"Higher or equal WAPE":ORANGE,"Lower WAPE":TEAL},labels={"random_standard":"Random test WAPE (%)","purged_chronological":"Purged test WAPE (%)"})
        max_v=float(p[["random_standard","purged_chronological"]].max().max());fig.add_shape(type="line",x0=0,y0=0,x1=max_v,y1=max_v,line=dict(dash="dash",color=GRAY))
        plot(fig,385,key="validation_scatter")
        c=st.selectbox("Inspect paired category",sorted(p.Category.unique()))
        r=p[p.Category.eq(c)].iloc[0]
        k=st.columns(3)
        with k[0]:kpi("Random WAPE",pct(r.random_standard),"Archived random score","gold")
        with k[1]:kpi("Purged WAPE",pct(r.purged_chronological),"Archived chronological score","teal")
        with k[2]:kpi("Difference",f'{r["Difference (purged − random)"]:+.1f} pp',"Different evaluation dates")
        insight("The protocols also evaluate different time periods. The difference is not a causal estimate of leakage alone.",warn=True)
    with st.container(border=True):
        section("Target-window audit",f"Chronological boundaries for {c}")
        audit=table("purged_chronological_54_splits.csv");r=audit[audit.Category.eq(c)].iloc[0]
        timeline=pd.DataFrame([{"Partition":i.title(),"Start":r[i+"_first_reference_date"],"Last reference":r[i+"_last_reference_date"],"Last target":r[i+"_last_target_date"]} for i in ["train","validation","test"]])
        for f in ["Start","Last reference","Last target"]:timeline[f]=pd.to_datetime(timeline[f])
        fig=px.timeline(timeline,x_start="Start",x_end="Last target",y="Partition",color="Partition",hover_data=["Last reference"],color_discrete_sequence=PALETTE);fig.update_yaxes(autorange="reversed")
        plot(fig,245,key="boundary_timeline")
        st.caption("Bars include each partition's last target date. Hover to inspect the last reference date.")
        st.metric("Maximum measured target-window overlap",pct(r.maximum_target_overlap_pct))
        with st.expander("Boundary details"): st.dataframe(timeline,hide_index=True,width="stretch")
    source("split_comparison_final_models.csv · purged_chronological_54_splits.csv")

elif page=="Uncertainty":
    header()
    insight("Original probabilistic experiments used exploratory validation with overlapping target windows. Coverage is empirical, not a guarantee for new observations.",warn=True)
    cols=st.columns(3)
    with cols[0]:kpi("Nominal interval","80%","Q10 to Q90","blue")
    with cols[1]:kpi("Raw observed coverage","26.19%","Jewellery – Earrings","gold")
    with cols[2]:kpi("Calibrated coverage","52.38%","Same category · X=Y=7","teal")
    with st.container(border=True):
        section("Coverage before and after","Jewellery – Earrings, exact example documented in the original README")
        data=pd.DataFrame({"Method":["Raw","Calibrated","Nominal"],"Coverage (%)":[26.19,52.38,80]})
        fig=px.bar(data,x="Coverage (%)",y="Method",orientation="h",color="Method",color_discrete_map={"Raw":ORANGE,"Calibrated":TEAL,"Nominal":BLUE},text_auto=".2f")
        fig.update_layout(showlegend=False);fig.update_xaxes(range=[0,100]);fig.add_vline(x=80,line_dash="dash",line_color=GRAY)
        plot(fig,245,key="uncertainty_coverage")
        insight("None of the seven high-demand observations were covered by the calibrated intervals in this category.")
    with st.container(border=True):
        section("Archived prediction panels","Inspect the original figures without changing their scientific context.")
        ch=st.segmented_control("Figure",["Coverage","Raw intervals","Calibrated intervals","Split comparison"],default="Coverage")
        fn={"Coverage":"prob_coverage.png","Raw intervals":"prob_intervals.png","Calibrated intervals":"prob_intervals_calibrated.png","Split comparison":"prob_split_comparison.png"}.get(ch,"prob_coverage.png")
        st.image(str(RESULTS/fn),width="stretch")
        st.download_button("Download original figure",(RESULTS/fn).read_bytes(),file_name=fn,mime="image/png")
    insight("Wider intervals can yield higher coverage at the cost of precision. Both empirical coverage and width need to be evaluated. This panel displays existing results, not newly generated quantile forecasts.")
    source("README.md · probabilistic forecasting notebook and result figures")
