# UCSH 4.9 — границы доказанного

Проверка от 20 декабря 2026 года. [Рукопись](../UCSH_Theory_Manuscript.pdf) · [Lean без Mathlib](../UCSHTheoryProofs.lean) · [Lean с Mathlib](../UCSHOperators.lean) · [Проверка блока](../verify_continuum.py).

## Что можно утверждать

| Уровень | Установлено | Граница вывода |
|---|---|---|
| Lean 4.10 | 27 лемм ядра и 17 с Mathlib. Проверены формулировки в исходниках, включая их гипотезы | 44 леммы не составляют формализацию рукописи |
| Z3 | Для 8 формул система ограничений несовместна. Ещё 3 допускают свидетелей | Только явные ограничения из [скрипта](../verify_ucsh_z3_proofs.py) |
| Аналитические выкладки §§1–12 | Плоский пример и тепловой след, расчёты фильтра, статической и динамической геометрии, препятствия для выбранных профилей | Требуют независимой проверки. Области неограниченных операторов и асимптотика не формализованы |
| Аналитические выкладки §§13–19 | Свободный спектральный пример, древесные вершины, условное нарушение знака и ограничение на независимые каналы | Заданы конкретное действие, состояния и продолжение. Вывод не охватывает все модели UCSH |
| Python | 58 тестов воспроизводят примеры, символьные вычисления и численные сравнения | В частности, 96 продольных замен не доказывают тождество Уорда для всех импульсов |

## Что добавляет §19

Для фиксированных цветов 1 и 2 в базисе xx, xy, yx, yy положим
$d=(1,0,0,1)^T$, $w=(0,1,-1,0)^T$. На стороне $1-u+i0$ при $u>1$ имеем

$$
H_0=A dd^T-B ww^T,\quad A=(1-u/4)^2\sqrt{u-1},\quad B=1/\sqrt{u-1}.
$$

Обмен даёт скалярное произведение поляризаций, контактный член даёт антисимметричную пару. Векторы ортогональны и имеют квадрат длины 2. Поэтому спектр равен $2A,-2B,0,0$. При $u=4$ отрицательное направление сохраняется на выбранной стороне. На противоположной стороне при этой энергии отрицательного направления нет.

Проверили добавку $\Delta H=\lambda Bww^T$ при $\lambda\ge0$. Это модель поглощающей части с заданным весом, без вывода из локального действия. Интеграл в §19 задаёт модуль спектрального вклада. При использовании той же стороны разреза для положительной добавки нужен минус перед интегралом. Положительность блока эквивалентна $\lambda\ge1$.

При этом оптическая теорема требует равенства $2H=G$, где $G$ — матрица скалярных произведений амплитуд переходов. Если старые переходы неизменны, новые конечные состояния ортогональны старым и $V^\dagger V=2\Delta H$, то

$$
2(H_0+\Delta H)-(G_0+V^\dagger V)=2H_0-G_0.
$$

На векторе $w$ остаток равен $-8B-w^TG_0w<0$ для любой положительно полуопределённой $G_0$. Даже при выполнении теста знака исходное расхождение остаётся. Следующий содержательный расчёт должен допускать изменение старых переходов или смешивание каналов и независимо выводить обе стороны равенства.

Lean проверяет сокращение одинаковой добавки в абелевой группе и критерий для целочисленной диагональной формы. Вывод матрицы из действия, комплексные граничные значения и физические предпосылки остаются аналитическими шагами.

## Что остаётся открытым

Унитарность взаимодействующей теории, петлевые поправки, физическая допустимость цветных внешних состояний, вывод полной динамики гравитации, происхождение поколений и доля тёмной материи не установлены.

## Воспроизведение и реестр Lean

Запустите `sh verify.sh --mathlib` в подготовленной среде по [README](../README.md). Скрипт повторно импортирует оба модуля и вызывает `#print axioms` для каждой теоремы. В прогоне 4.9 восемь лемм не зависят от аксиом. У остальных встречаются только стандартные зависимости Lean. Ни одна не использует `sorryAx`. Точные гипотезы даны в исходниках по ссылкам.

| Теорема | Зависимости |
|---|---|
| [UCSHTheory.split_reconstruct](../UCSHTheoryProofs.lean#L7) | нет |
| [UCSHTheory.projector_idempotent](../UCSHTheoryProofs.lean#L12) | нет |
| [UCSHTheory.kernel_trivial_of_injective](../UCSHTheoryProofs.lean#L17) | нет |
| [UCSHTheory.conjugate_product](../UCSHTheoryProofs.lean#L23) | propext |
| [UCSHTheory.flow_slope](../UCSHTheoryProofs.lean#L29) | propext, Quot.sound |
| [UCSHTheory.one_generation_charge_sums](../UCSHTheoryProofs.lean#L68) | нет |
| [UCSHTheory.conditional_expanded_mass_identity](../UCSHTheoryProofs.lean#L75) | propext, Quot.sound |
| [UCSHTheory.volume_cancel](../UCSHTheoryProofs.lean#L86) | propext, Quot.sound |
| [UCSHTheory.curvature_half](../UCSHTheoryProofs.lean#L90) | propext, Quot.sound |
| [UCSHTheory.shifted_coefficient](../UCSHTheoryProofs.lean#L95) | propext, Quot.sound |
| [UCSHTheory.shift_obstruction](../UCSHTheoryProofs.lean#L99) | propext, Quot.sound |
| [UCSHTheory.moving_difference](../UCSHTheoryProofs.lean#L106) | propext, Quot.sound |
| [UCSHTheory.equal_coefficients_require_static](../UCSHTheoryProofs.lean#L110) | propext, Quot.sound |
| [UCSHTheory.fourth_decomposition](../UCSHTheoryProofs.lean#L115) | propext, Quot.sound |
| [UCSHTheory.quadratic_profile_iff](../UCSHTheoryProofs.lean#L122) | propext, Classical.choice, Quot.sound |
| [UCSHTheory.profile_orders](../UCSHTheoryProofs.lean#L129) | нет |
| [UCSHTheory.reweighted_kg_numerator](../UCSHTheoryProofs.lean#L135) | propext, Quot.sound |
| [UCSHTheory.reweighted_kg_denominator](../UCSHTheoryProofs.lean#L140) | propext, Quot.sound |
| [UCSHTheory.majorant_ratio](../UCSHTheoryProofs.lean#L148) | propext, Quot.sound |
| [UCSHTheory.radial_cancellation](../UCSHTheoryProofs.lean#L162) | propext, Quot.sound |
| [UCSHTheory.mass_window](../UCSHTheoryProofs.lean#L166) | propext, Classical.choice, Quot.sound |
| [UCSHTheory.threshold_match](../UCSHTheoryProofs.lean#L170) | propext, Classical.choice, Quot.sound |
| [UCSHTheory.trace_counterexample](../UCSHTheoryProofs.lean#L176) | нет |
| [UCSHTheory.null_source_nonnegative](../UCSHTheoryProofs.lean#L179) | propext, Quot.sound |
| [UCSHTheory.gap_sign](../UCSHTheoryProofs.lean#L192) | propext, Classical.choice, Quot.sound |
| [UCSHTheory.opposite_sign_witness](../UCSHTheoryProofs.lean#L196) | propext, Quot.sound |
| [UCSHTheory.polarization_block_iff](../UCSHTheoryProofs.lean#L200) | propext, Quot.sound |
| [UCSHOperators.geometric_square](../UCSHOperators.lean#L10) | propext |
| [UCSHOperators.squares_agree_iff](../UCSHOperators.lean#L15) | propext |
| [UCSHOperators.symmetric_square](../UCSHOperators.lean#L25) | propext |
| [UCSHOperators.skew_square](../UCSHOperators.lean#L30) | propext |
| [UCSHOperators.krein_average](../UCSHOperators.lean#L35) | propext |
| [UCSHOperators.internal_mass](../UCSHOperators.lean#L40) | propext |
| [UCSHOperators.residue_numerator](../UCSHOperators.lean#L54) | propext |
| [UCSHOperators.commutator_product](../UCSHOperators.lean#L58) | propext |
| [UCSHOperators.pairing_frame_cancellation](../UCSHOperators.lean#L64) | propext |
| [UCSHOperators.inverse_variation](../UCSHOperators.lean#L72) | propext |
| [UCSHOperators.cubic_ward_cancellation](../UCSHOperators.lean#L83) | propext |
| [UCSHOperators.adjoint_jacobi](../UCSHOperators.lean#L92) | propext |
| [UCSHOperators.robin_rationalization](../UCSHOperators.lean#L99) | propext |
| [UCSHOperators.exchange_on_current](../UCSHOperators.lean#L106) | propext |
| [UCSHOperators.resolvent_difference](../UCSHOperators.lean#L112) | нет |
| [UCSHOperators.independent_cut_iff](../UCSHOperators.lean#L117) | нет |
| [UCSHOperators.independent_defect](../UCSHOperators.lean#L121) | propext |
