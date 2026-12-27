import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import math

st.title("☃️ Website Visitors Forecast")

df = pd.DataFrame({
    "Day": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
    "Weekend": [0,0,0,0,0,1,1,0,0,0,0,0,1,1,0,0,0,0,0,1],
    "Adverts": [0,0,1,0,1,1,0,0,1,0,1,0,1,1,0,0,1,0,1,1],
    "Visitors": [120,110,180,130,200,320,300,125,190,135,210,140,340,310,130,120,195,140,215,350]
})

with st.expander("Visitors Records"): st.dataframe(df) 
st.divider()

# TIME SERIES
st.subheader("📉 Time Series Analysis")

st.write("Visitors every day:")
st.line_chart(df.set_index("Day")["Visitors"])

st.write("Average Visitors: Weekend vs Weekday")
st.write(df.groupby("Weekend")["Visitors"].mean())

st.write("Average Visitors: Adverts vs No Adverts")
st.write(df.groupby("Adverts")["Visitors"].mean())

# MODEL
X = df[["Day", "Weekend", "Adverts"]]
y = df["Visitors"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, shuffle= False)

model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse= math.sqrt(mean_squared_error(y_test,pred))
r= r2_score(y_test,pred)

st.subheader("Result 🌳")
st.write("MAE:", round((mae),1), "visitors")
st.write("Root Tree:", round((rmse),1))
st.write("Coefficient:", round((r),3))
st.divider()

model2 = RandomForestRegressor(random_state=42)
model2.fit(X_train,y_train)
pred2 = model2.predict(X_test)

mae2 = mean_absolute_error(y_test, pred2)
rmse2= math.sqrt(mean_squared_error(y_test,pred2))
r1= r2_score(y_test,pred2)

st.subheader("Result 🫈")
st.write("MAE:", round((mae2),1), "visitors")
st.write("Root Forest:", round((rmse2),1))
st.write("Coefficient:", round((r1),3))
st.divider()

model3 =  GradientBoostingRegressor(random_state=42,max_depth=5)
model3.fit(X_train,y_train)
pred3 = model3.predict(X_test)

mae3 = mean_absolute_error(y_test, pred3)
rmse3= math.sqrt(mean_squared_error(y_test,pred3))
r3= r2_score(y_test,pred3)

st.subheader("Result 🏜️")
st.write("MAE:", round((mae3),1), "visitors")
st.write("Root Grad:", round((rmse3),1))
st.write("Coefficient:", round((r3),3))
st.divider()

model4 =  XGBRegressor(random_state=42,max_depth=5)
model4.fit(X_train,y_train)
pred4 = model4.predict(X_test)

mae4 = mean_absolute_error(y_test, pred4)
rmse4= math.sqrt(mean_squared_error(y_test,pred4))
r4= r2_score(y_test,pred4)

st.subheader("Result🚦")
st.write("MAE:", round((mae4),1), "visitors")
st.write("Root Boost:", round((rmse4),1))
st.write("Coefficient:", round((r4),3))
st.divider()


# FORECAST TOMORROW
st.subheader("Forecast 🕸️ Tomorrow")

day = st.slider("Day", 1, 30, 21)
weekend = st.selectbox("Weekend?", [0, 1])
adverts = st.selectbox("Adverts?", [0, 1])

if st.button("Forecast"):
    result = model4.predict([[day, weekend, adverts]])
    st.success(f"Forecasted Visitors: {round(result[0])}")