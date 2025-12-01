import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Streamlit 앱 설정
st.set_page_config(layout="wide")
st.title("🏃‍♀️ 피트니스 데이터 상관관계 분석 앱")
st.markdown("---")

# 1. 데이터 로드 함수 (캐싱 사용)
# st.cache_data를 사용하여 데이터를 한 번 로드하면 다시 실행될 때 메모리에서 빠르게 가져옵니다.
@st.cache_data
def load_data(file_path):
    # CSV 파일을 읽어옵니다. (사용자가 업로드한 파일명 사용)
    df = pd.read_csv(file_path, encoding='euc-kr') 
    
    # 신뢰할 수 있는 수치형 데이터만 필터링합니다.
    # 측정일, 센터명, 성별구분코드 등은 분석에서 제외합니다.
    numeric_df = df.select_dtypes(include=np.number)
    
    # 상관관계 계산 시 NaN 값은 제외하기 위해 dropna를 사용합니다.
    # 단, 전체 컬럼을 드롭하는 것은 위험할 수 있으므로, 필요하다면 중앙값 등으로 대체할 수 있으나, 
    # 상관관계 분석의 정확도를 위해 여기서는 단순 제외합니다.
    numeric_df = numeric_df.dropna(axis=1, how='all') # 전체가 NaN인 컬럼 제거
    
    return numeric_df

# 2. 데이터 파일 경로 설정 (사용자께서 업로드한 파일명을 그대로 사용)
file_path = "fitness data.xlsx - KS_NFA_FTNESS_MESURE_ITEM_MESUR.csv"

try:
    data = load_data(file_path)
    
    st.sidebar.header("⚙️ 분석 설정")
    st.sidebar.write(f"**총 {data.shape[0]}행**의 수치형 데이터로 분석을 시작합니다.")

    # 3. 상관 행렬 계산
    # .corr() 함수로 모든 수치형 컬럼 간의 피어슨 상관계수를 계산합니다.
    correlation_matrix = data.corr()

    # 4. 분석 함수 정의
    
    def find_extreme_correlation(corr_matrix, type):
        """가장 높거나 낮은 상관관계를 찾아주는 함수"""
        
        # 자기 자신과의 상관관계(1)를 제거하기 위해 상삼각 행렬(Upper Triangle)만 사용
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # 결과 저장 리스트
        result = []
        
        if type == 'positive':
            # 가장 높은 양의 상관관계를 찾습니다.
            max_corr = upper.max().max()
            pairs = upper[upper == max_corr].stack()
            for (var1, var2), value in pairs.items():
                result.append((var1, var2, value))
            return max_corr, result
        
        elif type == 'negative':
            # 가장 낮은 (음의) 상관관계를 찾습니다.
            min_corr = upper.min().min()
            pairs = upper[upper == min_corr].stack()
            for (var1, var2), value in pairs.items():
                result.append((var1, var2, value))
            return min_corr, result

    # 5. 상관관계 히트맵 시각화
    st.header("1. 전체 상관관계 히트맵")
    st.markdown("데이터 속성 간의 전반적인 상관관계를 한눈에 확인하세요.")
    
    # 히트맵 생성
    plt.figure(figsize=(15, 12))
    # cmap='coolwarm'는 양의 상관관계는 붉은색, 음의 상관관계는 푸른색으로 표시합니다.
    sns.heatmap(correlation_matrix, annot=False, fmt=".2f", cmap='coolwarm', cbar=True) 
    plt.title("전체 수치형 변수 간의 상관 행렬", fontsize=18)
    st.pyplot(plt)
    
    st.markdown("---")

    # 6. 극단값 찾기 버튼 및 결과 출력
    st.header("2. 주요 상관관계 분석")
    st.markdown("가장 강한 **양의 상관관계**와 **음의 상관관계**를 갖는 속성을 확인해 보세요.")

    col1, col2 = st.columns(2)

    with col1:
        # 양의 상관관계 버튼
        if st.button("➕ 가장 높은 양의 상관관계 보기", help="상관계수가 1에 가장 가까운 두 변수를 찾습니다."):
            max_value, positive_pairs = find_extreme_correlation(correlation_matrix, 'positive')
            
            st.success(f"**최고 양의 상관계수: {max_value:.4f}**")
            for var1, var2, value in positive_pairs:
                st.write(f"➡️ **{var1}**과(와) **{var2}**")
            
            # 히트맵을 강조하여 다시 시각화
            fig_pos, ax_pos = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                correlation_matrix.loc[[positive_pairs[0][0], positive_pairs[0][1]], 
                                       [positive_pairs[0][0], positive_pairs[0][1]]],
                annot=True, fmt=".4f", cmap='Greens', cbar=False, linewidths=.5, ax=ax_pos
            )
            ax_pos.set_title("최고 양의 상관관계 상세", fontsize=14)
            st.pyplot(fig_pos)

    with col2:
        # 음의 상관관계 버튼
        if st.button("➖ 가장 높은 음의 상관관계 보기", help="상관계수가 -1에 가장 가까운 두 변수를 찾습니다."):
            min_value, negative_pairs = find_extreme_correlation(correlation_matrix, 'negative')
            
            st.error(f"**최고 음의 상관계수: {min_value:.4f}**")
            for var1, var2, value in negative_pairs:
                st.write(f"➡️ **{var1}**과(와) **{var2}**")
                
            # 히트맵을 강조하여 다시 시각화
            fig_neg, ax_neg = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                correlation_matrix.loc[[negative_pairs[0][0], negative_pairs[0][1]], 
                                       [negative_pairs[0][0], negative_pairs[0][1]]],
                annot=True, fmt=".4f", cmap='Reds_r', cbar=False, linewidths=.5, ax=ax_neg
            )
            ax_neg.set_title("최고 음의 상관관계 상세", fontsize=14)
            st.pyplot(fig_neg)


except FileNotFoundError:
    st.error(f"🚨 **오류**: 파일을 찾을 수 없습니다. `{file_path}` 파일을 현재 작업 디렉토리에 넣어주세요.")
except Exception as e:
    st.error(f"데이터 처리 중 오류 발생: {e}")
