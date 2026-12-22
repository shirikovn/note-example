> Лекция Aligment из курса RL ШАД, лектор Павел Термичев, 2026-05-13

Сначала идёт база про LLM. Идея в том, что хотим, чтоб LLM-ка была не просто статмоделью,
но полезно отвечала пользователю, чтоб ему нравилось.

### Часть про SFT: как собирать данные, как оценивать и т. д.
Требования к идеальному ассистенту: честный, безопасный, полезный  
Pairwise-оценка — более стабильная и понятная, чем просто выставление оценки по шкале

> Метрики нужны, чтоб адекватно оценивать качество моделей

**Нюансы асессорской разметки:**
- порядок важен
- валидирование асессоров (honeypot'ы)
- нетранзитивные оценки

Проблемы: дорого, нестабильность $\Rightarrow$ нужно аппроксимировать нейросетью

### Аппроксимация оценки

Нужна модель, которая $r_\phi\colon (s, a) \mapsto r_\phi(s, a) \in \mathbb R$

С учётом попарной разметки мы хотим оптимизировать какую-то такую функцию:

$$
\mathbb E_{(s,a_w,a_l)\sim\mathcal D}
\bigl[\log\sigma\bigl(r_\phi(s,a_w)-r_\phi(s,a_l)\bigr)\bigr]
\to \max_\phi
\qquad (-\text{contrastive loss})
$$

$a_w$ — ответ, который лучше $a_l$, $s$ — запрос

Модель Брэдли — Терри:

$$
\begin{aligned}
P(a_w \succ a_l \mid s)
&= \frac{e^{r_\phi(s,a_w)}}{e^{r_\phi(s,a_w)}+e^{r_\phi(s,a_l)}} \\
&= \sigma\bigl(r_\phi(s,a_w)-r_\phi(s,a_l)\bigr)
\end{aligned}
$$

Попарная функция ошибки (кросс-энтропия):

$$
\mathcal L_{\mathrm{BT}}(s,a_w,a_l) = -\log P(a_w \succ a_l \mid s)
$$

> По итогу можем взять какую-нибудь LLM после претрейна и дообучить на этот лосс

По такой метрике можно лучше понимать, когда надо остановить обучение, можно выбирать модель / гиперпараметры,
ранжировать ответы модели (то есть нагенерить рандомные, а потом оценить лучшие, но если модель не очень большая)

### RL

Мы попали в ситуацию, когда есть плохо дифференцируемый функционал (как раз нейросетка оценки),
и мы попадаем в ситуацию для RL'а

#### Бандитский сетап

> Используется бандитский сетап: $a$ — ответ, $s$ — запрос

Оптимизационная задача:

$$
J(\theta) = \mathbb E_{s\sim\mathcal D}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
\bigl[r_\phi(s,a)\bigr] \to \max_\theta
$$

$r_\phi$ — reward model  
Можем решать с помощью RL-алгосов — например, PG (policy gradient):

Скрин 1. Суррогатная функция — это функция, которая даёт нужный градиент, нужна для PyTorch, например

$$
\nabla_\theta J(\theta) =
\mathbb E_{s\sim\mathcal D}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
\bigl[\nabla_\theta \log \pi_\theta(a\mid s)\,r_\phi(s,a)\bigr]
$$

$$
L(\theta) = \frac1m \sum_{i=1}^m \frac1n \sum_{j=1}^n
\log \pi_\theta(a_{ij}\mid s_i)\,r_\phi(s_i,a_{ij})
$$

> Важное отличие от классического RL'а: мы можем для состояния сгенерировать $n$ ответов. $m$, $n$ — это гиперпараметры

В чём проблема? — Высокая дисперсия. Как бороться? Использовать A2C (Advantage Actor-Critic)

$$
\nabla_\theta J(\theta) =
\mathbb E_{s\sim\mathcal D}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
\Bigl[\nabla_\theta \log \pi_\theta(a\mid s)
\bigl[r_\phi(s,a)-V_\psi(s)\bigr]\Bigr]
$$

$$
L(\theta) = \frac1m \sum_{i=1}^m \frac1n \sum_{j=1}^n
\log \pi_\theta(a_{ij}\mid s_i)
\bigl[r_\phi(s_i,a_{ij})-V_\psi(s_i)\bigr]
$$

Нужно найти и вычитать $V$-функцию — ещё одна LLM-ка, которая устроена так же, как и ревард-модель
($V_\psi(s)$ — это средний ревард на запрос)

> Критик улучшает стабильность обучения, без него обычно не учится

#### Tokenwise-сетап
$a_t$ — $t$-й токен  
$s_0$ — запрос  
$s_{t+1} = s_t \mathbin{\Vert} a_t$

Что тогда теперь будет наградой?

$$
r_t = r(s_t,a_t) =
\begin{cases}
0, & a_t \ne \mathrm{EOS}, \\
r_\phi(s_0,a), & a_t = \mathrm{EOS}.
\end{cases}
$$

Оптимизационная задача:

$$
J(\theta) =
\mathbb E_{s_0\sim\mathcal D}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s_0)}
\left[\sum_{t=0}^{|a|-1} r_t\right] \to \max_\theta
$$

Пока что разницы с предыдущим подходом не видно.

Но давайте выпишем A2C:

$$
\nabla_\theta J(\theta) =
\mathbb E_{s_0\sim\mathcal D}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s_0)}
\left[\sum_{t=0}^{|a|-1}
\nabla_\theta \log \pi_\theta(a_t\mid s_t)\,\hat A(s_t,a_t)\right]
$$

$$
\hat A(s_t,a_t) = \sum_{k=t}^{|a|-1} r_k - V_\psi(s_t)
$$

Меняется $V$-функция, теперь она работает на уровне токенов, а не целого запроса.

> Раньше учили так, но есть проблемы — слишком жирно, когда модели и так огромные

Вопросы:
- нужно ли отдельно хранить $V_\psi$
- хорошо ли работает $V_\psi$

Ещё одна проблема PG — метод on-policy. Мы плохо умеем генерить ответы модели в торче.
В силу оптимизации CUDA-кернелов и т. д. работает быстро, только когда много запросов на вход.
А в обучении хотим использовать небольшие батчи. Поэтому мы хотели бы off-policy.

Нам поможет великий и ужасный **PPO**! А именно механизм importance sampling.

Из $\pi_{\mathrm{old}}$ генерим, обучаем $\pi_\theta$  
Ещё нужен клиппинг, так как сэмплов не бесконечное кол-во

Упрощённая версия PPO (без взятия минимума, чтоб текли нужные градиенты, а не занулялись):

$$
\begin{aligned}
\rho_t(\theta) &= \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)} \\
L(\theta) &=
\mathbb E_{s_0\sim\mathcal D}
\mathbb E_{a\sim\pi_{\mathrm{old}}(\cdot\mid s_0)}
\Biggl[\sum_{t=0}^{|a|-1}
\operatorname{clip}\bigl(\rho_t(\theta),1-\varepsilon_l,1+\varepsilon_h\bigr)
\hat A(s_t,a_t)\Biggr] \\
\hat A(s_t,a_t) &= \sum_{k=t}^{|a|-1} r_k - V_\psi(s_t)
\end{aligned}
$$

Оставшиеся проблемы: $V$-функция, по сути, это средняя награда из этого состояния.
Так как мы генерируем больше чем один ответ, то можем как раз и воспользоваться этим и для $s_0$ оценить  
**GRPO**:

$$
\hat V(s_0) = \frac1n \sum_{j=1}^n r_\phi(s_0,a_j),
\qquad \hat V(s_t) \coloneqq \hat V(s_0)
$$

Тогда благодаря всему этому можем отказаться от сети для $V$. Теперь у нас не совсем A2C, но ничего не ломается
с точки зрения теории

При этом в этом случае отличие токенвайз-постановки и бандитского сетапа сохраняется. Токенвайз стабильнее.

**А что в бандитской постановке-то?**  
Используем среднее геометрическое, чтоб не занулялось всё (численная проблема именно решается):

**GSPO — SOTA**:

$$
\nabla_\theta J(\theta) =
\mathbb E_{s\sim\mathcal D}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
\Bigl[\nabla_\theta \log \pi_\theta(a\mid s)
\bigl[r_\phi(s,a)-V_\psi(s)\bigr]\Bigr]
$$

$$
\begin{aligned}
\rho_{ij}(\theta) &=
\left(\frac{\pi_\theta(a_{ij}\mid s_i)}{\pi_{\mathrm{old}}(a_{ij}\mid s_i)}\right)^{1/|a_{ij}|} \\
L(\theta) &= \frac1m \sum_{i=1}^m \frac1n \sum_{j=1}^n
\operatorname{clip}\bigl(\rho_{ij}(\theta),1-\varepsilon_l,1+\varepsilon_h\bigr)
\bigl[r_\phi(s_i,a_{ij})-\hat V(s_i)\bigr] \\
\hat V(s_i) &= \frac1n \sum_{j=1}^n r_\phi(s_i,a_{ij})
\end{aligned}
$$

> Идея с моделью пользователя — это только зарождающаяся концепция

### Exploration
Не совсем понятно, что делать — стандартные подходы не подходят

Имеет место доменный сдвиг — начинает страдать ревард-модель, можно постоянно дообучать,
можно запретить далеко уходить от SFT-модели (считая KL-дивергенцию).

Прямой KL-штраф максимизирует энтропию обучаемой политики:

$$
\begin{aligned}
D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{SFT}})
&= \mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
\left[\log \frac{\pi_\theta(a\mid s)}{\pi_{\mathrm{SFT}}(a\mid s)}\right] \\
&= -\mathcal H(\pi_\theta(\cdot\mid s))
-\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
\bigl[\log \pi_{\mathrm{SFT}}(a\mid s)\bigr]
\end{aligned}
$$

Обратный KL-штраф равносилен подмешиванию supervised-примеров в RL-обучение,
если эти примеры были порождены SFT-моделью:

$$
\begin{aligned}
D_{\mathrm{KL}}(\pi_{\mathrm{SFT}} \Vert \pi_\theta)
&= \mathbb E_{a\sim\pi_{\mathrm{SFT}}(\cdot\mid s)}
\left[\log \frac{\pi_{\mathrm{SFT}}(a\mid s)}{\pi_\theta(a\mid s)}\right] \\
&= -\mathcal H(\pi_{\mathrm{SFT}}(\cdot\mid s))
-\mathbb E_{a\sim\pi_{\mathrm{SFT}}(\cdot\mid s)}
\bigl[\log \pi_\theta(a\mid s)\bigr]
\end{aligned}
$$

### Новый прорывной метод DPO
GSPO требует сотни видеокарт, медленно сходится или вообще не сходится.

Стандартный подход для алаймента:

1. Провести Supervised Fine-Tuning
2. Дистиллировать предпочтения людей в модель награды — Reward Model
3. Оптимизировать награду с помощью обучения с подкреплением — RL

Посмотрим новый метод, который позволит сохранить ресы (относительно), в бандитской постановке.

Теоретический результат DPO:  
по $\pi_\theta$ в теории можем находить ревард, для которого эта политика будет оптимальной  
потом, учитывая Брэдли — Терри, можем сначала найти ревард, а потом найти политику

$$
\mathbb E_{s\sim\mathcal D}\Bigl[
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}[r_\phi(s,a)]
-\beta D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot\mid s) \Vert \pi_{\mathrm{SFT}}(\cdot\mid s)\bigr)
\Bigr] \to \max_\theta
$$

$$
\pi^*(a\mid s) =
\frac{\pi_{\mathrm{SFT}}(a\mid s)\,e^{r_\phi(s,a)/\beta}}{Z(s)}
$$

$$
r_\theta(s,a) = \beta \log \frac{\pi_\theta(a\mid s)}{\pi_{\mathrm{SFT}}(a\mid s)}
+ \beta \log Z(s)
$$

$$
\begin{aligned}
\mathcal L_{\mathrm{BT}}(s,a_w,a_l)
&= -\log \sigma\bigl(r_\theta(s,a_w)-r_\theta(s,a_l)\bigr) \\
&= -\log \sigma\left(
\beta \log \frac{\pi_\theta(a_w\mid s)}{\pi_{\mathrm{SFT}}(a_w\mid s)}
-\beta \log \frac{\pi_\theta(a_l\mid s)}{\pi_{\mathrm{SFT}}(a_l\mid s)}
\right)
\end{aligned}
$$

![Прямая оптимизация предпочтений (Direct Preference Optimization). Сравнение RLHF и DPO](aligment_rlhf_dpo.svg)

DPO — это очень сильный бейзлайн, когда-то был SOTA

> А вот так кстати выглядят форумлы написанные от руки на айпаде и сохраненные в svg:

![пример формулы](formula.svg)
