"""Gera os conjuntos de dados SINTÉTICOS dos estudos de caso (uso didático)."""
import numpy as np
import pandas as pd


def credito(n=8000, seed=7):
    rng = np.random.default_rng(seed)
    idade = rng.integers(21, 71, n)
    renda = np.clip(rng.lognormal(np.log(3500), 0.55, n), 1300, 45000).round(2)
    tempo_emprego = np.clip(rng.gamma(2.0, 2.5, n) * (idade - 18) / 25, 0, idade - 18).round(1)
    prazo = rng.choice([12, 24, 36, 48, 60], n, p=[0.15, 0.3, 0.25, 0.15, 0.15])
    valor = (renda * rng.uniform(1, 10, n)).round(-2)
    parcela = valor * (1 + 0.022 * prazo) / prazo
    comprometimento = (parcela / renda).round(3)
    score = np.clip(rng.normal(640, 110, n), 300, 950).round()
    atrasos = rng.poisson(np.clip(0.9 - (score - 640) / 300, 0.05, 2.5))
    emprest_ant = rng.poisson(1.4, n)
    uso_cartao = rng.beta(2, 3, n).round(3)
    possui_imovel = (rng.random(n) < (0.15 + 0.6 * (idade - 21) / 50)).astype(int)
    estado_civil = rng.choice(['solteiro', 'casado', 'divorciado', 'viuvo'], n, p=[0.42, 0.42, 0.12, 0.04])
    escolaridade = rng.choice(['fundamental', 'medio', 'superior', 'pos_graduacao'], n, p=[0.15, 0.45, 0.3, 0.1])
    canal = rng.choice(['app', 'agencia', 'correspondente'], n, p=[0.55, 0.25, 0.2])

    logit = (-2.45 + 4.0 * (comprometimento - 0.3) - 0.0085 * (score - 640) + 0.55 * atrasos
             + 1.3 * (uso_cartao - 0.4) - 0.04 * np.minimum(tempo_emprego, 15) - 0.35 * possui_imovel
             + 0.35 * (canal == 'correspondente') - 0.25 * np.isin(escolaridade, ['superior', 'pos_graduacao'])
             + 0.012 * np.maximum(30 - idade, 0) + rng.normal(0, 0.45, n))
    inad = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    # variável com vazamento de dados (só existe DEPOIS da inadimplência)
    cobranca = np.where(inad == 1, rng.random(n) < 0.83, rng.random(n) < 0.015).astype(int)

    df = pd.DataFrame({
        'id_cliente': np.arange(100001, 100001 + n), 'idade': idade, 'estado_civil': estado_civil,
        'escolaridade': escolaridade, 'renda_mensal': renda, 'tempo_emprego_anos': tempo_emprego,
        'possui_imovel': possui_imovel, 'canal_contratacao': canal, 'valor_emprestimo': valor,
        'prazo_meses': prazo, 'comprometimento_renda': comprometimento, 'score_bureau': score,
        'atrasos_12m': atrasos, 'emprestimos_anteriores': emprest_ant, 'uso_limite_cartao': uso_cartao,
        'em_cobranca_juridica': cobranca, 'inadimplente': inad})
    # valores ausentes realistas
    for col, frac in [('tempo_emprego_anos', 0.04), ('score_bureau', 0.025), ('uso_limite_cartao', 0.03)]:
        idx = rng.choice(n, int(frac * n), replace=False)
        df.loc[idx, col] = np.nan
    return df


def churn(n=7000, seed=11):
    rng = np.random.default_rng(seed)
    meses = np.clip(rng.exponential(22, n), 1, 72).astype(int)
    contrato = rng.choice(['mensal', 'anual', 'bienal'], n, p=[0.55, 0.27, 0.18])
    internet = rng.choice(['fibra', 'cabo', 'sem_internet'], n, p=[0.48, 0.37, 0.15])
    servicos = rng.integers(0, 6, n)
    base = np.where(internet == 'fibra', 129, np.where(internet == 'cabo', 89, 49))
    mensalidade = (base + 9 * servicos + rng.normal(0, 8, n)).round(2)
    total = (mensalidade * meses * rng.uniform(0.95, 1.02, n)).round(2)
    chamados = rng.poisson(np.where(internet == 'fibra', 1.1, 0.7))
    quedas = np.clip(rng.gamma(1.5, 25, n), 0, 400).round()
    pagamento = rng.choice(['boleto', 'cartao_credito', 'debito_automatico', 'pix'], n, p=[0.3, 0.3, 0.25, 0.15])
    idade = rng.integers(18, 80, n)
    dependentes = rng.poisson(0.8, n)
    dados_gb = np.clip(rng.lognormal(np.log(60), 0.7, n) * (internet != 'sem_internet'), 0, 900).round(1)
    reajuste = (rng.random(n) < 0.3).astype(int)
    nps = np.clip(np.round(rng.normal(7.2, 2.0, n) - 0.6 * chamados - 0.006 * quedas), 0, 10)

    risco = (-2.75 + 3.0 * np.exp(-meses / 6) + 1.15 * (contrato == 'mensal') - 0.9 * (contrato == 'bienal')
             + 1.5 * ((quedas > 70) & (internet == "fibra")) + 0.32 * chamados + 0.55 * reajuste * (mensalidade > 120)
             + 0.4 * (pagamento == 'boleto') - 0.18 * servicos - 0.22 * (nps - 7) + 0.25 * (idade < 25)
             - 0.12 * dependentes + rng.normal(0, 0.4, n))
    ch = (rng.random(n) < 1 / (1 + np.exp(-risco))).astype(int)
    df = pd.DataFrame({
        'id_assinante': [f'TN{100000 + i}' for i in range(n)], 'idade': idade, 'dependentes': dependentes,
        'meses_contrato': meses, 'tipo_contrato': contrato, 'plano_internet': internet,
        'servicos_adicionais': servicos, 'forma_pagamento': pagamento, 'mensalidade': mensalidade,
        'total_gasto': total, 'uso_dados_gb_mes': dados_gb, 'chamados_suporte_90d': chamados,
        'minutos_queda_sinal_mes': quedas, 'reajuste_recente': reajuste, 'nps_ultima_pesquisa': nps,
        'churn': ch})
    idx = rng.choice(n, int(0.06 * n), replace=False)
    df.loc[idx, 'nps_ultima_pesquisa'] = np.nan
    return df


if __name__ == '__main__':
    c = credito(); c.to_csv('EC01_dados_credito.csv', index=False)
    t = churn(); t.to_csv('EC02_dados_churn.csv', index=False)
    print('crédito', c.shape, c.inadimplente.mean().round(3), c.isna().sum().sum())
    print('churn', t.shape, t.churn.mean().round(3), t.isna().sum().sum())
