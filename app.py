"""Run with streamlit run app.py; uses genuine uploaded GA1 monthly data only."""
import pandas as pd
import streamlit as st
import plotly.express as px
from forecast_engine import load_monthly,evaluate,forecast_next

st.set_page_config(page_title='Malaysia Food Price Forecast Lab',page_icon='🛒',layout='wide')
st.title('Malaysia Essential Food Price Forecast Lab')
st.caption('WQD7001 | PriceCatcher | Monthly state-level monitored median prices — not national CPI')
upload=st.file_uploader('Upload monthly_median_prices.csv from your executed GA1 notebook',type='csv')
if upload is None:
    st.info('Upload your genuine GA1_pricecatcher_outputs/monthly_median_prices.csv file to run real model evaluation and forecasting. No example values are presented as real results.')
    st.stop()
try:
    df=load_monthly(upload)
    st.success(f'Loaded {len(df):,} product–state–month records across {df.month.nunique()} months.')
    c1,c2,c3=st.columns(3)
    c1.metric('Products',df.family.nunique());c2.metric('Areas',df.state.nunique());c3.metric('Last observed month',df.month.max().strftime('%b %Y'))
    st.subheader('Historical monitored prices')
    col1,col2=st.columns(2)
    family=col1.selectbox('Food category',sorted(df.family.unique()))
    states=col2.multiselect('Areas',sorted(df.state.unique()),default=sorted(df.state.unique()))
    selection=df[(df.family==family)&(df.state.isin(states))]
    st.plotly_chart(px.line(selection,x='month',y='median_price',color='state',markers=True,labels={'median_price':'Monthly median price (RM)','month':'Month'}),use_container_width=True)
    st.subheader('Forecast evaluation')
    st.caption('Held-out last eight observed months. Models fit on earlier months only; test-month lag features use previously observed prices.')
    if st.button('Evaluate models and forecast next month',type='primary'):
        with st.spinner('Evaluating chronological holdout...'):
            result=evaluate(df,test_months=8)
            st.session_state['results']=result
            st.session_state['forecast']=forecast_next(df,result['best_method'])
    if 'results' in st.session_state:
        res=st.session_state['results']
        st.write('Train:',res['train_start'],'to',res['train_end'],'| Test:',res['test_start'],'to',res['test_end'])
        st.dataframe(res['metrics'].round(3),hide_index=True,use_container_width=True)
        st.success('Best holdout MAE: '+res['best_method'])
        pred=res['predictions']
        view=pred[(pred.family==family)&(pred.state.isin(states))]
        st.plotly_chart(px.line(view,x='month',y=['actual','prediction'],color='method',facet_row='state',labels={'value':'Price (RM)'}),use_container_width=True)
        st.subheader('Next-month forecast')
        fc=st.session_state['forecast']
        st.dataframe(fc,hide_index=True,use_container_width=True)
        st.download_button('Download forecasts CSV',fc.to_csv(index=False),'next_month_forecasts.csv','text/csv')
        st.download_button('Download model comparison CSV',res['metrics'].to_csv(index=False),'model_comparison.csv','text/csv')
except Exception as e:
    st.error(f'Unable to process input: {e}')
    st.caption('Check that the file is the exact monthly_median_prices.csv output of the GA1 notebook.')
st.markdown('---')
st.caption('Limitations: monitored retail prices, not a representative inflation index; forecasts are statistical estimates and do not account explicitly for future policy or supply shocks.')
