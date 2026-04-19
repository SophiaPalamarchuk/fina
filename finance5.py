# Семінарське завдання 5
# Розрахунок справедливої ціни опціону і хедж-стратегії європейського типу

from dataclasses import dataclass


@dataclass
class OptionResult:
    student_number: int
    S0: float
    Su: float
    Sd: float
    K: float
    alpha: float
    beta: float
    p_star: float
    f_up: float
    f_down: float
    fair_price: float
    beta0: float
    gamma0: float
    beta1: float
    gamma1: float
    X1_up: float
    X1_down: float


def call_payoff(S: float, K: float) -> float:
    """Виплата європейського call-опціону."""
    return max(0.0, S - K)


def solve_option_for_student(student_number: int, strike: float | None = None) -> OptionResult:
    """
    Розв'язок для семінарського завдання 5.
    
    За умовою:
      S0 = 3000 + n*50
      Su = 3500 + n*100
      Sd = 2600 + n*50

    Якщо strike не задано, беремо K = S0
    (аналогічно методичному прикладу, де страйк дорівнює початковій ціні).
    """
    n = student_number

    S0 = 3000 + n * 50
    Su = 3500 + n * 100
    Sd = 2600 + n * 50

    K = S0 if strike is None else strike

    # Параметри моделі
    alpha = Sd / S0 - 1.0
    beta = Su / S0 - 1.0

    a = 0.0  # банк не нараховує проценти
    p_star = (a - alpha) / (beta - alpha)

    # Виплати опціону
    f_up = call_payoff(Su, K)
    f_down = call_payoff(Sd, K)

    # Справедлива ціна
    fair_price = (f_up * p_star + f_down * (1.0 - p_star)) / (1.0 + a)

    # Початковий портфель
    X0 = fair_price
    beta0 = 0.0
    gamma0 = X0 / S0

    # Хедж-портфель у моменті 0->1
    gamma1 = (f_up - f_down) / (S0 * (beta - alpha))
    beta1 = X0 - gamma1 * S0

    # Перевірка в кінці періоду
    X1_up = beta1 * 1.0 + gamma1 * Su
    X1_down = beta1 * 1.0 + gamma1 * Sd

    return OptionResult(
        student_number=n,
        S0=S0,
        Su=Su,
        Sd=Sd,
        K=K,
        alpha=alpha,
        beta=beta,
        p_star=p_star,
        f_up=f_up,
        f_down=f_down,
        fair_price=fair_price,
        beta0=beta0,
        gamma0=gamma0,
        beta1=beta1,
        gamma1=gamma1,
        X1_up=X1_up,
        X1_down=X1_down,
    )


def print_result(result: OptionResult) -> None:
    """Красивий вивід розв'язку."""
    print("=" * 72)
    print("СЕМІНАРСЬКЕ ЗАВДАННЯ 5")
    print("Розрахунок справедливої ціни опціону і хедж-стратегії")
    print("=" * 72)

    print(f"Номер студента n = {result.student_number}")
    print(f"S0 = {result.S0:.2f}")
    print(f"Su = {result.Su:.2f}")
    print(f"Sd = {result.Sd:.2f}")
    print(f"K  = {result.K:.2f}")
    print()

    print("1. Параметри моделі")
    print(f"alpha = Sd / S0 - 1 = {result.alpha:.6f}")
    print(f"beta  = Su / S0 - 1 = {result.beta:.6f}")
    print(f"p*    = (0 - alpha) / (beta - alpha) = {result.p_star:.6f}")
    print()

    print("2. Виплати опціону")
    print(f"f(Su) = max(0, Su - K) = {result.f_up:.2f}")
    print(f"f(Sd) = max(0, Sd - K) = {result.f_down:.2f}")
    print()

    print("3. Справедлива ціна опціону")
    print(
        f"C0 = f(Su)*p* + f(Sd)*(1-p*) = "
        f"{result.f_up:.2f}*{result.p_star:.6f} + "
        f"{result.f_down:.2f}*{1 - result.p_star:.6f}"
    )
    print(f"C0 = {result.fair_price:.6f}")
    print()

    print("4. Початковий портфель інвестора")
    print(f"(beta0, gamma0) = ({result.beta0:.6f}, {result.gamma0:.6f})")
    print()

    print("5. Хедж-стратегія")
    print(
        f"gamma1 = (f(Su) - f(Sd)) / (S0*(beta - alpha)) = {result.gamma1:.6f}"
    )
    print(
        f"beta1  = X0 - gamma1*S0 = {result.fair_price:.6f} - "
        f"{result.gamma1:.6f}*{result.S0:.2f} = {result.beta1:.6f}"
    )
    print(f"Отже, портфель: ({result.beta0:.6f}, {result.gamma0:.6f}) -> ({result.beta1:.6f}, {result.gamma1:.6f})")
    print()

    print("6. Перевірка хеджу")
    print(f"X1(up)   = beta1 + gamma1*Su = {result.X1_up:.6f}")
    print(f"f(Su)    = {result.f_up:.6f}")
    print(f"X1(down) = beta1 + gamma1*Sd = {result.X1_down:.6f}")
    print(f"f(Sd)    = {result.f_down:.6f}")
    print()

    if abs(result.X1_up - result.f_up) < 1e-8 and abs(result.X1_down - result.f_down) < 1e-8:
        print("Хедж перевірено: портфель точно відтворює виплати опціону.")
    else:
        print("Увага: перевірка хеджу не зійшлася, перевір формули.")


if __name__ == "__main__":
    # ВВЕДИ СВІЙ НОМЕР У СПИСКУ ГРУПИ
    student_number = 1

    # Якщо треба свій страйк, задай його тут.
    # Якщо None, буде K = S0
    strike_price = None

    result = solve_option_for_student(student_number, strike_price)
    print_result(result)