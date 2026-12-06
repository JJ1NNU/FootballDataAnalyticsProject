# 골키퍼 공 장악 속도 ×3의 근거 조사 (2026-12-07)

**결론:** 3배를 데이터로 추정한 출처는 없다. LaurieOnTracking 코드에 2020-06-01(커밋 fa82917) 손으로 넣은 값이고, 이후 논문들은 근거 없이 그대로 쓴다.

- **Spearman 2017 (SSAC, Pass Probabilities):** 모든 선수에게 같은 λ(4.30)를 맞췄고, 골키퍼 전용 값은 없다. 포지션별 receiving efficiency에서 골키퍼는 0.65로, 같은 편 패스 0.80보다 낮다. 즉 같은 λ로도 모델이 골키퍼의 공 받기를 실제보다 많게 예측했다(3배 상향과 반대 방향).
- **Spearman 2018 (Beyond xG):** 장악 속도는 공격 λ와 수비 κλ 두 가지뿐이고, 골키퍼 전용 값은 없다.
- **LaurieOnTracking:** `lambda_gk = lambda_def*3.0  # ... (because they can catch it)`. 데이터 근거는 없다. 수비팀 골키퍼에만 적용한다.
- **그대로 쓴 논문:** Novillo 외 2025(Chaos Solitons Fractals), da Silva 외 2025(Sci Rep), Umemoto & Fujii 2023(공개 코드), C-OBSO(Laurie 코드 사용). 모두 고정값이다.
- **다른 처리:**
  - Fernández & Bornn 2018: 골키퍼 처리 없음.
  - Higgins 외 2023: 골키퍼를 제외.
  - Mendes-Neves 외 2025: 일반 선수로 취급.
  - 골키퍼 전용 반응시간이나 도달 반경을 넣은 피치 컨트롤 논문은 찾지 못했다.

출처 URL은 조사 에이전트 보고 원문에 있고, 핵심은 다음과 같다.
- Spearman 2017: static.hudl.com/craft/downloads/SSAC17-Physics-Based-Modeling-of-Pass-Probabilities-in-Soccer.pdf
- LaurieOnTracking: github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking/blob/master/Metrica_PitchControl.py
- da Silva 외 2025: pmc.ncbi.nlm.nih.gov/articles/PMC12589445/
