# 통계학입문 과제 1 — 정규분포 (Python 학생용)
# 이름: CHENG YI CHIH  학번: 2026191073
# 목표: 정규분포의 표준화, 확률, 분위수, 확률밀도 그래프를 계산함
# 실행 전: pip install numpy scipy matplotlib

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# [상황] 시험 점수 X는 평균 70점, 표준편차 10점의 정규분포를 따름
# X ~ N(70, 10^2)

# 문제 1. 평균(mu)과 표준편차(sigma)를 변수에 저장할 것
mu = 70
sigma = 10

# 문제 2. 85점의 Z-score를 계산할 것
# Z = (관측값 - 평균) / 표준편차
score = 85
z_score = (score - mu) / sigma

# 문제 3. 80점 이상 받을 확률 P(X >= 80)을 구할 것
# 연속형 분포에서는 P(X >= 80) = P(X > 80)
p_above_80 = stats.norm.sf(80, loc=mu, scale=sigma)

# 문제 4. 60~80점 사이 확률 P(60 <= X <= 80)을 구할 것
p_60_to_80 = (
    stats.norm.cdf(80, loc=mu, scale=sigma)
    - stats.norm.cdf(60, loc=mu, scale=sigma)
)

# 문제 5. 상위 5%에 해당하는 점수(95백분위수)를 구할 것
cutoff_top_5 = stats.norm.ppf(0.95, loc=mu, scale=sigma)

# 계산 결과 출력
print('2. Z-score:', z_score)
print('3. P(X >= 80):', p_above_80)
print('4. P(60 <= X <= 80):', p_60_to_80)
print('5. 상위 5% 기준점:', cutoff_top_5)

# 문제 6. 정규분포의 확률밀도함수 그래프를 그릴 것
x = np.linspace(40, 100, 400)
y = stats.norm.pdf(x, loc=mu, scale=sigma)

plt.plot(x, y, label='Normal density')
plt.axvline(mu, linestyle='--', label='Mean = 70')
plt.title('Exam scores: Normal distribution')
plt.xlabel('Score')
plt.ylabel('Density')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# [서술] 위 결과가 뜻하는 바를 2~3문장으로 작성할 것
# 답:
# 85점의 Z-score는 1.5이므로, 85점은 평균보다 표준편차 1.5개만큼 높다.
# 80점 이상을 받을 확률은 약 15.87%이고, 60~80점 사이에 점수가 있을 확률은 약 68.27%이다.
# 상위 5%의 기준 점수는 약 82.64점이며, 그래프는 평균 70점을 중심으로 대칭인 정규분포를 나타낸다.
