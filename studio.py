from io import BytesIO
from textwrap import wrap
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

W="Test WAPE (%)"
def diagnosis(row):
    gap=row["Improvement (pp)"]
    bias=row["Test Bias"]
    diff=f"{abs(gap):.2f} percentage points {'below' if gap>0 else 'above'} the baseline" if abs(gap)>.00001 else "equal to the baseline"
    return (f"{row.Model} was selected on validation. Its test WAPE was {row[W]:.2f}%, {diff}. "
            + (f"On average it {'overestimated' if bias>0 else 'underestimated'} demand by {abs(bias):,.1f} units per forecast window." if abs(bias)>.001 else "Mean signed error was zero."))

def report(row,frame):
    from reportlab.pdfgen.canvas import Canvas
    b=BytesIO()
    p=Canvas(b,pagesize=(595,842))
    def label(x,y,s,size=11,color="#151E4B",bold=False):
        p.setFillColor(color);p.setFont("Helvetica-Bold" if bold else "Helvetica",size);p.drawString(x,y,s)
    p.setFillColor("#2F45E0");p.rect(0,689,595,153,fill=1,stroke=0)
    label(38,799,"DEMAND INTELLIGENCE   /   MININGFUL",11,"#FFFFFF",True)
    for i,s in enumerate(wrap(row.Category,40)):label(38,755-25*i,s,21,"#FFFFFF",True)
    label(38,658,"Purged chronological evaluation   /   X = 7 days, Y = 7 days",13,bold=True)
    for i,s in enumerate(wrap(diagnosis(row),88)):label(38,626-i*17,s)
    label(38,535,"Test WAPE by model",16,bold=True)
    for i,(_,r) in enumerate(frame.sort_values(W).iterrows()):
        y=495-39*i
        label(38,y,r.Model,10)
        p.setFillColor("#2F45E0" if row.Model==r.Model else "#B6C3F7")
        p.rect(210,y-2,270*r[W]/max(1,frame[W].max()),13,fill=1,stroke=0)
        label(491,y,f"{r[W]:.2f}%")
    label(38,323,"The darker bar identifies the model chosen on validation.",10)
    for i,line in enumerate([["Model","MAE","RMSE","R squared","Bias"]]+[[r.Model]+[f"{r[m]:.2f}" for m in ["Test MAE","Test RMSE","Test R2","Test Bias"]] for _,r in frame.iterrows()]):
        for x,s in zip([38,215,300,385,485],line):label(x,274-i*26,s,10,bold=i==0)
    label(38,112,"Results apply to this historical holdout period. Future performance may differ.",10)
    label(38,83,"Source   /   purged_chronological_54_models.csv",10)
    label(38,56,"Hayat Waldi    /    UCI Online Retail",10,bold=True)
    p.save();return b.getvalue()

def battle(d):
    st.subheader("Model Battle")
    scope=st.selectbox("Category for comparison",["All categories"]+sorted(d.Category.unique()))
    a=d if scope=="All categories" else d[d.Category==scope]
    names=list(a.Model.unique())
    l,r=st.columns(2)
    one=l.selectbox("First model",names,index=names.index("Random Forest"))
    others=[n for n in names if n!=one]
    two=r.selectbox("Second model",others,index=others.index("XGBoost") if "XGBoost" in others else 0)
    table=a.pivot(index="Category",columns="Model",values=W)
    gap=table[one]-table[two]
    st.caption(f"Lower test WAPE across {len(gap)} categories · {one} wins {sum(gap<0)} · {two} wins {sum(gap>0)} · {sum(gap==0)} ties")
    rows=[]
    for metric in [W,"Test MAE","Test RMSE","Test R2","Test Bias"]:
        u,v=a.groupby("Model")[metric].median().loc[[one,two]]
        delta=(abs(u)-abs(v)) if metric=="Test Bias" else (v-u if metric=="Test R2" else u-v)
        rows.append([metric,u,v,"Tie" if abs(delta)<1e-8 else one if delta<0 else two])
    t=pd.DataFrame(rows,columns=["Metric",one,two,"Better score"])
    st.dataframe(t,hide_index=True,width="stretch")
    st.caption("All-category values are medians. Higher R² and bias closer to zero are preferred. Lower errors are better.")
    st.download_button("Export comparison",t.to_csv(index=False),file_name="comparison.csv")
def overlap_demo():
    st.subheader("Which days are shared?")
    st.caption("Illustrative timeline for two forecast origins. The archived scores below remain fixed.")
    a,b,c=st.columns(3)
    x=a.select_slider("Window X",options=[7,14,28])
    y=b.select_slider("Lead Y",options=[1,7,14],value=7)
    gap=c.slider("Days between origins",1,45,3)
    common=max(0,x-gap)
    f=go.Figure()
    for offset,name,col in [(0,"Training target","#2F45E0"),(gap,"Test target","#0FA882")]:
        f.add_bar(y=[name],x=[x],base=[offset+y],orientation="h",marker_color=col,hovertemplate=f"Days {offset+y} to {offset+y+x-1}<extra></extra>")
    if common:f.add_vrect(x0=gap+y,x1=x+y,fillcolor="#FF5C46",opacity=.5,line_width=0)
    f.add_vline(x=gap,line_dash="dot",annotation_text="Test origin")
    f.update_layout(height=210,showlegend=False,margin=dict(t=30,b=15,l=5,r=8),xaxis=dict(range=[0,gap+y+x+1],title="Days since training origin"))
    st.plotly_chart(f,width="stretch")
    st.write(f"**{common} shared days out of {x}** · {common/x:.1%} of the window.")
    if gap<x+y:st.warning(f"The complete training target is still unknown at the test origin. With these settings, allow at least {x+y} days between origins.")
    else:st.success("The training target is fully observed before the test origin.")
