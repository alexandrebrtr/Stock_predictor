import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import signal
import sys

# =============================================================================
# CONFIGURATION
# =============================================================================

PREDICTIONS_FOLDER = "predictions"
HISTORY_FILE = os.path.join(PREDICTIONS_FOLDER, "historique.csv")
ETF_HISTORY_FILE = os.path.join(PREDICTIONS_FOLDER, "historique_etf.csv")
GRAPHS_FOLDER = os.path.join(PREDICTIONS_FOLDER, "graphiques")

# Liste des principaux ETFs mondiaux
MAJOR_ETFS = {
    # US - Indices larges
    'SPY': 'S&P 500',
    'QQQ': 'Nasdaq 100',
    'DIA': 'Dow Jones',
    'IWM': 'Russell 2000',
    'VTI': 'Total US Market',
    'VOO': 'Vanguard S&P 500',
    
    # Secteurs
    'XLK': 'Technologie',
    'XLF': 'Finance',
    'XLE': 'Énergie',
    'XLV': 'Santé',
    'XLI': 'Industrie',
    'XLY': 'Conso. Discr.',
    'XLP': 'Conso. Base',
    'XLU': 'Utilities',
    'XLRE': 'Immobilier',
    
    # International
    'EFA': 'Europe/Asie',
    'EEM': 'Marchés Émergents',
    'VWO': 'Vanguard Émergents',
    'VEA': 'Marchés Développés',
    
    # Obligations
    'TLT': 'Obligations 20+ ans',
    'BND': 'Obligations Total',
    'HYG': 'High Yield',
    
    # Commodités
    'GLD': 'Or',
    'SLV': 'Argent',
    'USO': 'Pétrole',
    
    # Thématiques
    'ARKK': 'ARK Innovation',
    'SOXX': 'Semi-conducteurs',
    'IBB': 'Biotech',
}

REFRESH_INTERVAL = 60
stop_live = False


# =============================================================================
# COULEURS TERMINAL
# =============================================================================

class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    RESET = '\033[0m'


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def print_banner():
    banner = f"""
{Colors.CYAN}{Colors.BOLD}
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║        📈  STOCK PRICE PREDICTOR  📉                      ║
    ║                                                           ║
    ║        Modèle: Mouvement Brownien Géométrique             ║
    ║        Méthode: Simulation Monte Carlo                    ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
{Colors.RESET}"""
    print(banner)


# =============================================================================
# GESTION DES FICHIERS ET HISTORIQUE
# =============================================================================

def init_folders():
    """Crée les dossiers et fichiers nécessaires"""
    os.makedirs(PREDICTIONS_FOLDER, exist_ok=True)
    os.makedirs(GRAPHS_FOLDER, exist_ok=True)
    
    # Historique des prédictions manuelles
    if not os.path.exists(HISTORY_FILE):
        df = pd.DataFrame(columns=[
            'id', 'date_prediction', 'heure', 'ticker', 'entreprise',
            'type', 'prix_actuel', 'horizon_jours', 'volatilite', 'drift',
            'prix_moyen_predit', 'prix_median_predit', 'ic_95_bas',
            'ic_95_haut', 'ic_80_bas', 'ic_80_haut', 'prob_hausse',
            'prob_gain_10pct', 'prob_perte_10pct', 'prix_min_simule',
            'prix_max_simule', 'variation_prevue_pct', 'fichier_graphique'
        ])
        df.to_csv(HISTORY_FILE, index=False)
    
    # Historique des ETFs (snapshots du dashboard)
    if not os.path.exists(ETF_HISTORY_FILE):
        df = pd.DataFrame(columns=[
            'id', 'date', 'heure', 'ticker', 'categorie', 'prix_actuel',
            'horizon_jours', 'prix_prevu', 'variation_pct', 'prob_hausse',
            'prob_gain_10pct', 'prob_perte_10pct', 'volatilite',
            'ic_95_bas', 'ic_95_haut'
        ])
        df.to_csv(ETF_HISTORY_FILE, index=False)


def save_prediction(ticker, company_name, current_price, days, volatility, 
                    drift, results, graph_file="", pred_type="Manuel") -> int:
    """Sauvegarde une prédiction dans l'historique principal"""
    df = pd.read_csv(HISTORY_FILE)
    new_id = len(df) + 1
    
    new_entry = {
        'id': new_id,
        'date_prediction': datetime.now().strftime('%Y-%m-%d'),
        'heure': datetime.now().strftime('%H:%M:%S'),
        'ticker': ticker.upper(),
        'entreprise': company_name,
        'type': pred_type,
        'prix_actuel': round(current_price, 2),
        'horizon_jours': days,
        'volatilite': round(volatility * 100, 2),
        'drift': round(drift * 100, 2),
        'prix_moyen_predit': round(results['mean'], 2),
        'prix_median_predit': round(results['median'], 2),
        'ic_95_bas': round(results['ci_95'][0], 2),
        'ic_95_haut': round(results['ci_95'][1], 2),
        'ic_80_bas': round(results['ci_80'][0], 2),
        'ic_80_haut': round(results['ci_80'][1], 2),
        'prob_hausse': round(results['prob_up'] * 100, 2),
        'prob_gain_10pct': round(results['prob_10_up'] * 100, 2),
        'prob_perte_10pct': round(results['prob_10_down'] * 100, 2),
        'prix_min_simule': round(results['min'], 2),
        'prix_max_simule': round(results['max'], 2),
        'variation_prevue_pct': round((results['mean'] / current_price - 1) * 100, 2),
        'fichier_graphique': graph_file
    }
    
    df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
    df.to_csv(HISTORY_FILE, index=False)
    return new_id


def save_etf_snapshot(etf_results: list, days: int):
    """Sauvegarde un snapshot des prédictions ETF"""
    if not etf_results:
        return
    
    df = pd.read_csv(ETF_HISTORY_FILE)
    current_id = len(df)
    
    new_entries = []
    for r in etf_results:
        current_id += 1
        new_entries.append({
            'id': current_id,
            'date': datetime.now().strftime('%Y-%m-%d'),
            'heure': datetime.now().strftime('%H:%M:%S'),
            'ticker': r['ticker'],
            'categorie': r.get('category', ''),
            'prix_actuel': round(r['price'], 2),
            'horizon_jours': days,
            'prix_prevu': round(r['predicted'], 2),
            'variation_pct': round(r['change_pct'], 2),
            'prob_hausse': round(r['prob_up'], 2),
            'prob_gain_10pct': round(r['prob_10_up'], 2),
            'prob_perte_10pct': round(r['prob_10_down'], 2),
            'volatilite': round(r['volatility'], 2),
            'ic_95_bas': round(r['ci_95_low'], 2),
            'ic_95_haut': round(r['ci_95_high'], 2),
        })
    
    df = pd.concat([df, pd.DataFrame(new_entries)], ignore_index=True)
    df.to_csv(ETF_HISTORY_FILE, index=False)
    
    return len(new_entries)


def load_history() -> pd.DataFrame:
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame()


def load_etf_history() -> pd.DataFrame:
    if os.path.exists(ETF_HISTORY_FILE):
        return pd.read_csv(ETF_HISTORY_FILE)
    return pd.DataFrame()


# =============================================================================
# FONCTIONS DE PRÉDICTION
# =============================================================================

def fetch_stock_data(ticker: str, period: str = "1y") -> tuple:
    """Récupère les données et calcule les paramètres"""
    try:
        stock = yf.Ticker(ticker)
        data = stock.history(period=period)
        
        if data.empty:
            return None, None, None, None, "Ticker introuvable"
        
        info = stock.info
        company_name = info.get('longName', info.get('shortName', ticker.upper()))
        
        current_price = data['Close'].iloc[-1]
        
        log_returns = np.log(data['Close'] / data['Close'].shift(1)).dropna()
        volatility = log_returns.std() * np.sqrt(252)
        drift = log_returns.mean() * 252
        
        return current_price, volatility, drift, company_name, None
        
    except Exception as e:
        return None, None, None, None, str(e)


def monte_carlo_simulation(current_price, drift, volatility, days, simulations=5000) -> dict:
    """Simulation Monte Carlo"""
    dt = 1 / 252
    
    Z = np.random.standard_normal((simulations, days))
    
    paths = np.zeros((simulations, days + 1))
    paths[:, 0] = current_price
    
    for t in range(1, days + 1):
        paths[:, t] = paths[:, t-1] * np.exp(
            (drift - 0.5 * volatility**2) * dt +
            volatility * np.sqrt(dt) * Z[:, t-1]
        )
    
    final_prices = paths[:, -1]
    
    return {
        'paths': paths,
        'final_prices': final_prices,
        'mean': np.mean(final_prices),
        'median': np.median(final_prices),
        'std': np.std(final_prices),
        'min': np.min(final_prices),
        'max': np.max(final_prices),
        'ci_95': (np.percentile(final_prices, 2.5), np.percentile(final_prices, 97.5)),
        'ci_80': (np.percentile(final_prices, 10), np.percentile(final_prices, 90)),
        'ci_50': (np.percentile(final_prices, 25), np.percentile(final_prices, 75)),
        'prob_up': np.mean(final_prices > current_price),
        'prob_10_up': np.mean(final_prices > current_price * 1.10),
        'prob_10_down': np.mean(final_prices < current_price * 0.90),
    }


def quick_prediction(ticker: str, days: int = 30) -> dict:
    """Prédiction rapide pour un ticker"""
    try:
        current_price, volatility, drift, company_name, error = fetch_stock_data(ticker, period="6mo")
        
        if error:
            return None
        
        results = monte_carlo_simulation(current_price, drift, volatility, days, simulations=3000)
        
        return {
            'ticker': ticker,
            'name': company_name,
            'price': current_price,
            'predicted': results['mean'],
            'change_pct': (results['mean'] / current_price - 1) * 100,
            'prob_up': results['prob_up'] * 100,
            'volatility': volatility * 100,
            'drift': drift * 100,
            'ci_95_low': results['ci_95'][0],
            'ci_95_high': results['ci_95'][1],
            'prob_10_up': results['prob_10_up'] * 100,
            'prob_10_down': results['prob_10_down'] * 100,
            'results': results,  # Garder les résultats complets
        }
    except:
        return None


# =============================================================================
# DASHBOARD ETF LIVE
# =============================================================================

def fetch_all_etfs(etf_list: dict, days: int = 30) -> list:
    """Récupère les prédictions pour tous les ETFs en parallèle"""
    results = []
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        future_to_etf = {
            executor.submit(quick_prediction, ticker, days): (ticker, name) 
            for ticker, name in etf_list.items()
        }
        
        for future in as_completed(future_to_etf):
            ticker, name = future_to_etf[future]
            try:
                result = future.result()
                if result:
                    result['category'] = name
                    results.append(result)
            except:
                pass
    
    return results


def display_etf_dashboard(results: list, refresh_time: str, days: int, save_count: int = 0):
    """Affiche le dashboard ETF"""
    
    clear_screen()
    
    print(f"""
{Colors.CYAN}{Colors.BOLD}
    ╔═══════════════════════════════════════════════════════════════════════════════════════╗
    ║                           📊  ETF LIVE DASHBOARD  📊                                  ║
    ║                     Prédictions Monte Carlo - Horizon: {days} jours                      ║
    ╚═══════════════════════════════════════════════════════════════════════════════════════╝
{Colors.RESET}
    {Colors.YELLOW}⏱  MAJ: {refresh_time}  |  🔄 Refresh: {REFRESH_INTERVAL}s  |  💾 Sauvegardés: {save_count}  |  Ctrl+C pour quitter{Colors.RESET}
""")
    
    if not results:
        print(f"\n  {Colors.RED}⏳ Chargement des données...{Colors.RESET}")
        return
    
    results_sorted = sorted(results, key=lambda x: x['prob_up'], reverse=True)
    
    header = f"""
    {Colors.BOLD}{'─' * 120}{Colors.RESET}
    {Colors.BOLD}{'Ticker':<8} {'Catégorie':<18} {'Prix ($)':<10} {'Prévu ($)':<10} {'Var.':<9} {'P(↑)':<8} {'P(+10%)':<8} {'P(-10%)':<8} {'Vol.':<8} {'IC 95%':<22}{Colors.RESET}
    {Colors.BOLD}{'─' * 120}{Colors.RESET}"""
    
    print(header)
    
    for r in results_sorted:
        if r['change_pct'] >= 2:
            var_color = Colors.GREEN + Colors.BOLD
        elif r['change_pct'] >= 0:
            var_color = Colors.GREEN
        elif r['change_pct'] >= -2:
            var_color = Colors.RED
        else:
            var_color = Colors.RED + Colors.BOLD
        
        if r['prob_up'] >= 55:
            prob_color = Colors.GREEN
        elif r['prob_up'] >= 45:
            prob_color = Colors.YELLOW
        else:
            prob_color = Colors.RED
        
        if r['prob_up'] >= 60:
            signal = "🟢"
        elif r['prob_up'] >= 50:
            signal = "🟡"
        else:
            signal = "🔴"
        
        ic_range = f"${r['ci_95_low']:.2f} - ${r['ci_95_high']:.2f}"
        
        print(f"    {signal} {r['ticker']:<6} {r['category']:<18} ${r['price']:<9.2f} ${r['predicted']:<9.2f} {var_color}{r['change_pct']:>+6.2f}%{Colors.RESET}  {prob_color}{r['prob_up']:>5.1f}%{Colors.RESET}   {r['prob_10_up']:>5.1f}%   {r['prob_10_down']:>5.1f}%   {r['volatility']:>5.1f}%  {ic_range}")
    
    print(f"    {Colors.BOLD}{'─' * 120}{Colors.RESET}")
    
    # Stats globales
    avg_prob_up = np.mean([r['prob_up'] for r in results])
    avg_change = np.mean([r['change_pct'] for r in results])
    bullish_count = sum(1 for r in results if r['prob_up'] >= 50)
    bearish_count = len(results) - bullish_count
    
    sentiment_color = Colors.GREEN if avg_prob_up >= 50 else Colors.RED
    sentiment = "HAUSSIER 📈" if avg_prob_up >= 50 else "BAISSIER 📉"
    
    print(f"""
    {Colors.BOLD}📊 RÉSUMÉ DU MARCHÉ{Colors.RESET}
    {'─' * 50}
    • ETFs analysés:        {len(results)}
    • Sentiment global:     {sentiment_color}{sentiment}{Colors.RESET}
    • Prob. hausse moyenne: {sentiment_color}{avg_prob_up:.1f}%{Colors.RESET}
    • Variation moyenne:    {avg_change:+.2f}%
    • Haussiers: {Colors.GREEN}{bullish_count}{Colors.RESET} | Baissiers: {Colors.RED}{bearish_count}{Colors.RESET}
    """)
    
    print(f"    {Colors.GREEN}{Colors.BOLD}🚀 TOP 3 HAUSSIERS{Colors.RESET}")
    for r in results_sorted[:3]:
        print(f"       • {r['ticker']:<6} {r['category']:<15} {Colors.GREEN}{r['change_pct']:+.2f}%{Colors.RESET} (P↑: {r['prob_up']:.1f}%)")
    
    print(f"\n    {Colors.RED}{Colors.BOLD}📉 TOP 3 BAISSIERS{Colors.RESET}")
    for r in results_sorted[-3:]:
        print(f"       • {r['ticker']:<6} {r['category']:<15} {Colors.RED}{r['change_pct']:+.2f}%{Colors.RESET} (P↑: {r['prob_up']:.1f}%)")


def run_etf_live_dashboard(days: int = 30, etf_selection: dict = None, save_to_history: bool = True):
    """Lance le dashboard live des ETFs"""
    global stop_live
    stop_live = False
    
    if etf_selection is None:
        etf_selection = MAJOR_ETFS
    
    total_saved = 0
    
    def signal_handler(sig, frame):
        global stop_live
        stop_live = True
        print(f"\n\n{Colors.YELLOW}⏹  Arrêt du dashboard...{Colors.RESET}")
        time.sleep(1)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    print(f"\n{Colors.CYAN}🚀 Démarrage du dashboard ETF Live...{Colors.RESET}")
    print(f"{Colors.YELLOW}⏳ Chargement de {len(etf_selection)} ETFs...{Colors.RESET}")
    
    while not stop_live:
        try:
            results = fetch_all_etfs(etf_selection, days)
            refresh_time = datetime.now().strftime('%H:%M:%S')
            
            # ✅ SAUVEGARDE DANS L'HISTORIQUE
            if save_to_history and results:
                saved = save_etf_snapshot(results, days)
                total_saved += saved
            
            display_etf_dashboard(results, refresh_time, days, total_saved)
            
            for _ in range(REFRESH_INTERVAL):
                if stop_live:
                    break
                time.sleep(1)
                
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n{Colors.RED}Erreur: {e}{Colors.RESET}")
            time.sleep(5)
    
    print(f"\n{Colors.GREEN}✅ Dashboard arrêté. {total_saved} prédictions sauvegardées au total.{Colors.RESET}")


def select_etf_categories():
    """Permet de sélectionner les catégories d'ETFs"""
    
    categories = {
        '1': ('Indices US', ['SPY', 'QQQ', 'DIA', 'IWM', 'VTI', 'VOO']),
        '2': ('Secteurs', ['XLK', 'XLF', 'XLE', 'XLV', 'XLI', 'XLY', 'XLP', 'XLU', 'XLRE']),
        '3': ('International', ['EFA', 'EEM', 'VWO', 'VEA']),
        '4': ('Obligations', ['TLT', 'BND', 'HYG']),
        '5': ('Commodités', ['GLD', 'SLV', 'USO']),
        '6': ('Thématiques', ['ARKK', 'SOXX', 'IBB']),
        '7': ('Tous les ETFs', list(MAJOR_ETFS.keys())),
    }
    
    print(f"""
{Colors.BOLD}  📂 SÉLECTION DES ETFs{Colors.RESET}

  1. 🇺🇸 Indices US (SPY, QQQ, DIA...)
  2. 🏭 Secteurs (XLK, XLF, XLE...)
  3. 🌍 International (EFA, EEM...)
  4. 📜 Obligations (TLT, BND...)
  5. 🥇 Commodités (GLD, SLV, USO)
  6. 🚀 Thématiques (ARKK, SOXX...)
  7. 📊 Tous les ETFs ({len(MAJOR_ETFS)})
  8. ✏️  Personnalisé
""")
    
    choice = input(f"  {Colors.CYAN}➤{Colors.RESET} Votre choix: ").strip()
    
    if choice in categories:
        _, tickers = categories[choice]
        return {t: MAJOR_ETFS.get(t, t) for t in tickers}
    elif choice == '8':
        custom = input(f"  {Colors.CYAN}➤{Colors.RESET} Tickers séparés par virgules: ").strip()
        tickers = [t.strip().upper() for t in custom.split(',')]
        return {t: t for t in tickers}
    else:
        return MAJOR_ETFS


def etf_dashboard_menu():
    """Menu pour le dashboard ETF"""
    
    print(f"\n{Colors.BOLD}  ⚙️  CONFIGURATION DU DASHBOARD{Colors.RESET}\n")
    
    selected_etfs = select_etf_categories()
    
    print(f"""
  {Colors.YELLOW}Horizon de prédiction:{Colors.RESET}
  1. 7 jours     3. 30 jours    5. 90 jours
  2. 14 jours    4. 60 jours    6. Personnalisé
""")
    
    horizons = {1: 7, 2: 14, 3: 30, 4: 60, 5: 90}
    
    try:
        h_choice = int(input(f"  {Colors.CYAN}➤{Colors.RESET} Horizon (1-6): ").strip())
        if h_choice in horizons:
            days = horizons[h_choice]
        elif h_choice == 6:
            days = int(input(f"  {Colors.CYAN}➤{Colors.RESET} Nombre de jours: "))
        else:
            days = 30
    except:
        days = 30
    
    print(f"""
  {Colors.YELLOW}Intervalle de rafraîchissement:{Colors.RESET}
  1. 30 secondes    3. 2 minutes     5. 10 minutes
  2. 1 minute       4. 5 minutes
""")
    
    intervals = {1: 30, 2: 60, 3: 120, 4: 300, 5: 600}
    
    try:
        i_choice = int(input(f"  {Colors.CYAN}➤{Colors.RESET} Intervalle (1-5): ").strip())
        global REFRESH_INTERVAL
        REFRESH_INTERVAL = intervals.get(i_choice, 60)
    except:
        pass
    
    # ✅ OPTION DE SAUVEGARDE
    save_choice = input(f"\n  {Colors.CYAN}➤{Colors.RESET} Sauvegarder dans l'historique? (O/n): ").strip().lower()
    save_to_history = save_choice != 'n'
    
    print(f"\n{Colors.GREEN}✅ Configuration:{Colors.RESET}")
    print(f"   • {len(selected_etfs)} ETFs sélectionnés")
    print(f"   • Horizon: {days} jours")
    print(f"   • Rafraîchissement: {REFRESH_INTERVAL}s")
    print(f"   • Sauvegarde: {'Oui ✅' if save_to_history else 'Non ❌'}")
    
    input(f"\n{Colors.YELLOW}Appuyez sur Entrée pour lancer le dashboard...{Colors.RESET}")
    
    run_etf_live_dashboard(days, selected_etfs, save_to_history)


# =============================================================================
# AFFICHAGE HISTORIQUE ET STATISTIQUES
# =============================================================================

def display_history_table():
    """Affiche l'historique des prédictions manuelles"""
    df = load_history()
    
    if df.empty:
        print(f"\n{Colors.YELLOW}📭 Aucune prédiction manuelle enregistrée.{Colors.RESET}")
        return
    
    print(f"""
{Colors.CYAN}{'═' * 105}
{Colors.BOLD}  📋 HISTORIQUE DES PRÉDICTIONS MANUELLES
{'═' * 105}{Colors.RESET}
""")
    
    print(f"  {'ID':<4} {'Date':<12} {'Type':<8} {'Ticker':<8} {'Prix ($)':<10} {'Jours':<6} {'Prévu ($)':<12} {'Var. (%)':<10} {'P(↑) %':<8}")
    print(f"  {'-'*4} {'-'*12} {'-'*8} {'-'*8} {'-'*10} {'-'*6} {'-'*12} {'-'*10} {'-'*8}")
    
    for _, row in df.tail(20).iterrows():
        var_color = Colors.GREEN if row['variation_prevue_pct'] >= 0 else Colors.RED
        pred_type = str(row.get('type', 'Manuel'))[:7]
        print(f"  {int(row['id']):<4} {row['date_prediction']:<12} {pred_type:<8} {row['ticker']:<8} ${row['prix_actuel']:<9.2f} {int(row['horizon_jours']):<6} ${row['prix_moyen_predit']:<11.2f} {var_color}{row['variation_prevue_pct']:>+8.2f}%{Colors.RESET} {row['prob_hausse']:<8.1f}")
    
    print(f"\n  {Colors.BOLD}Total: {len(df)} prédiction(s) (20 dernières affichées){Colors.RESET}")
    print(f"{Colors.CYAN}{'═' * 105}{Colors.RESET}")


def display_etf_history():
    """Affiche l'historique des prédictions ETF"""
    df = load_etf_history()
    
    if df.empty:
        print(f"\n{Colors.YELLOW}📭 Aucune prédiction ETF enregistrée.{Colors.RESET}")
        return
    
    print(f"""
{Colors.CYAN}{'═' * 110}
{Colors.BOLD}  📊 HISTORIQUE DES PRÉDICTIONS ETF (Dashboard Live)
{'═' * 110}{Colors.RESET}
""")
    
    # Grouper par date/heure pour montrer les snapshots
    df['snapshot'] = df['date'] + ' ' + df['heure']
    snapshots = df['snapshot'].unique()
    
    print(f"  {Colors.BOLD}Nombre de snapshots: {len(snapshots)}{Colors.RESET}")
    print(f"  {Colors.BOLD}Total prédictions: {len(df)}{Colors.RESET}")
    print(f"  {Colors.BOLD}ETFs uniques: {df['ticker'].nunique()}{Colors.RESET}\n")
    
    # Afficher les 5 derniers snapshots
    print(f"  {Colors.YELLOW}📸 5 derniers snapshots:{Colors.RESET}\n")
    
    for snapshot in list(snapshots)[-5:]:
        snap_df = df[df['snapshot'] == snapshot]
        avg_prob = snap_df['prob_hausse'].mean()
        avg_var = snap_df['variation_pct'].mean()
        sentiment = "🟢 Haussier" if avg_prob >= 50 else "🔴 Baissier"
        
        print(f"  📅 {snapshot}")
        print(f"     • ETFs: {len(snap_df)} | Prob. moy: {avg_prob:.1f}% | Var. moy: {avg_var:+.2f}% | {sentiment}")
    
    print(f"\n{Colors.CYAN}{'═' * 110}{Colors.RESET}")


def display_statistics():
    """Affiche les statistiques globales combinées"""
    df_manual = load_history()
    df_etf = load_etf_history()
    
    print(f"""
{Colors.CYAN}{'═' * 80}
{Colors.BOLD}  📊 STATISTIQUES GLOBALES
{'═' * 80}{Colors.RESET}
""")
    
    # Stats manuelles
    print(f"{Colors.BOLD}  📝 PRÉDICTIONS MANUELLES{Colors.RESET}")
    print(f"  {'─' * 60}")
    
    if df_manual.empty:
        print(f"  Aucune prédiction manuelle.")
    else:
        print(f"""
  • Nombre total:               {len(df_manual)}
  • Actifs uniques:             {df_manual['ticker'].nunique()}
  • Variation moyenne prévue:   {df_manual['variation_prevue_pct'].mean():+.2f}%
  • Prob. hausse moyenne:       {df_manual['prob_hausse'].mean():.1f}%
  • Volatilité moyenne:         {df_manual['volatilite'].mean():.2f}%
""")
        
        print(f"  {Colors.BOLD}Top 5 actifs analysés:{Colors.RESET}")
        for i, (ticker, count) in enumerate(df_manual['ticker'].value_counts().head(5).items(), 1):
            print(f"    {i}. {ticker:<8} - {count} prédiction(s)")
    
    # Stats ETF
    print(f"\n{Colors.BOLD}  📺 PRÉDICTIONS ETF (Dashboard Live){Colors.RESET}")
    print(f"  {'─' * 60}")
    
    if df_etf.empty:
        print(f"  Aucune prédiction ETF.")
    else:
        df_etf['snapshot'] = df_etf['date'] + ' ' + df_etf['heure']
        num_snapshots = df_etf['snapshot'].nunique()
        
        print(f"""
  • Nombre total de prédictions: {len(df_etf)}
  • Nombre de snapshots:         {num_snapshots}
  • ETFs uniques:                {df_etf['ticker'].nunique()}
  • Variation moyenne prévue:    {df_etf['variation_pct'].mean():+.2f}%
  • Prob. hausse moyenne:        {df_etf['prob_hausse'].mean():.1f}%
""")
        
        # Top ETFs par performance moyenne prévue
        print(f"  {Colors.BOLD}Top 5 ETFs (par variation moyenne):{Colors.RESET}")
        top_etfs = df_etf.groupby('ticker')['variation_pct'].mean().sort_values(ascending=False).head(5)
        for i, (ticker, var) in enumerate(top_etfs.items(), 1):
            color = Colors.GREEN if var >= 0 else Colors.RED
            print(f"    {i}. {ticker:<8} - {color}{var:+.2f}%{Colors.RESET}")
        
        # Flop ETFs
        print(f"\n  {Colors.BOLD}Flop 5 ETFs (par variation moyenne):{Colors.RESET}")
        flop_etfs = df_etf.groupby('ticker')['variation_pct'].mean().sort_values().head(5)
        for i, (ticker, var) in enumerate(flop_etfs.items(), 1):
            color = Colors.GREEN if var >= 0 else Colors.RED
            print(f"    {i}. {ticker:<8} - {color}{var:+.2f}%{Colors.RESET}")
    
    # Stats combinées
    total_predictions = len(df_manual) + len(df_etf)
    print(f"""
{Colors.BOLD}  📈 TOTAL COMBINÉ{Colors.RESET}
  {'─' * 60}
  • Total prédictions:  {total_predictions}
""")
    
    print(f"{Colors.CYAN}{'═' * 80}{Colors.RESET}")


def display_etf_ticker_history(ticker: str):
    """Affiche l'historique d'un ETF spécifique"""
    df = load_etf_history()
    df_ticker = df[df['ticker'].str.upper() == ticker.upper()]
    
    if df_ticker.empty:
        print(f"\n{Colors.YELLOW}📭 Aucune prédiction trouvée pour {ticker.upper()}{Colors.RESET}")
        return
    
    print(f"""
{Colors.CYAN}{'═' * 80}
{Colors.BOLD}  📋 HISTORIQUE ETF: {ticker.upper()}
{'═' * 80}{Colors.RESET}
""")
    
    print(f"  {'Date':<12} {'Heure':<10} {'Prix ($)':<10} {'Prévu ($)':<10} {'Var.':<10} {'P(↑)':<8}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    
    for _, row in df_ticker.tail(20).iterrows():
        var_color = Colors.GREEN if row['variation_pct'] >= 0 else Colors.RED
        print(f"  {row['date']:<12} {row['heure']:<10} ${row['prix_actuel']:<9.2f} ${row['prix_prevu']:<9.2f} {var_color}{row['variation_pct']:>+8.2f}%{Colors.RESET} {row['prob_hausse']:<8.1f}%")
    
    # Moyennes
    print(f"\n  {Colors.BOLD}Moyennes:{Colors.RESET}")
    print(f"  • Variation moyenne: {df_ticker['variation_pct'].mean():+.2f}%")
    print(f"  • Prob. hausse moy:  {df_ticker['prob_hausse'].mean():.1f}%")
    print(f"  • Volatilité moy:    {df_ticker['volatilite'].mean():.2f}%")
    
    print(f"\n{Colors.CYAN}{'═' * 80}{Colors.RESET}")


def export_all_data():
    """Exporte toutes les données"""
    df_manual = load_history()
    df_etf = load_etf_history()
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    try:
        # Export Excel avec plusieurs feuilles
        with pd.ExcelWriter(os.path.join(PREDICTIONS_FOLDER, f"export_complet_{timestamp}.xlsx")) as writer:
            if not df_manual.empty:
                df_manual.to_excel(writer, sheet_name='Prédictions Manuelles', index=False)
            if not df_etf.empty:
                df_etf.to_excel(writer, sheet_name='Prédictions ETF', index=False)
        
        print(f"\n{Colors.GREEN}✅ Export Excel réussi: predictions/export_complet_{timestamp}.xlsx{Colors.RESET}")
        
    except ImportError:
        # Fallback CSV
        if not df_manual.empty:
            df_manual.to_csv(os.path.join(PREDICTIONS_FOLDER, f"export_manuel_{timestamp}.csv"), index=False)
        if not df_etf.empty:
            df_etf.to_csv(os.path.join(PREDICTIONS_FOLDER, f"export_etf_{timestamp}.csv"), index=False)
        
        print(f"\n{Colors.GREEN}✅ Export CSV réussi dans le dossier predictions/{Colors.RESET}")
        print(f"{Colors.YELLOW}💡 Installe openpyxl pour l'export Excel: pip3 install openpyxl{Colors.RESET}")


# =============================================================================
# PRÉDICTION MANUELLE
# =============================================================================

def display_results(ticker, company_name, current_price, volatility, drift, days, results):
    """Affiche les résultats détaillés"""
    change_mean = (results['mean'] / current_price - 1) * 100
    
    print(f"""
{Colors.CYAN}{'═' * 65}
{Colors.BOLD}  📊 RÉSULTATS - {ticker.upper()}
{'═' * 65}{Colors.RESET}

  🏢 {company_name}
  📅 Horizon: {days} jours

  💵 Prix actuel:         ${current_price:,.2f}
  📊 Prix moyen prévu:    ${results['mean']:,.2f} ({change_mean:+.2f}%)
  
  🎯 IC 95%: ${results['ci_95'][0]:,.2f} - ${results['ci_95'][1]:,.2f}
  
  📈 Prob. hausse:  {results['prob_up']:.1%}
  🚀 Prob. +10%:    {results['prob_10_up']:.1%}
  💥 Prob. -10%:    {results['prob_10_down']:.1%}
  
  σ Volatilité:     {volatility:.2%}
  μ Drift:          {drift:+.2%}
{Colors.CYAN}{'═' * 65}{Colors.RESET}
""")


def plot_results(ticker, current_price, days, results, prediction_id, show_graph=True) -> str:
    """Génère les graphiques"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{ticker.upper()} - Prévision à {days} jours', fontsize=14, fontweight='bold')
    
    ax1 = axes[0]
    sample = results['paths'][np.random.choice(len(results['paths']), 100, replace=False)]
    for path in sample:
        ax1.plot(path, alpha=0.2, linewidth=0.5, color='steelblue')
    
    median_path = [np.median(results['paths'][:, i]) for i in range(days + 1)]
    ax1.plot(median_path, color='red', linewidth=2, label='Médiane')
    ax1.axhline(y=current_price, color='black', linestyle='--', label=f'Actuel: ${current_price:.2f}')
    ax1.set_xlabel('Jours')
    ax1.set_ylabel('Prix ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.hist(results['final_prices'], bins=50, density=True, alpha=0.7, color='steelblue')
    ax2.axvline(x=current_price, color='black', linestyle='--', linewidth=2)
    ax2.axvline(x=results['mean'], color='red', linewidth=2)
    ax2.set_xlabel('Prix ($)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f"{ticker.upper()}_{prediction_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    filepath = os.path.join(GRAPHS_FOLDER, filename)
    plt.savefig(filepath, dpi=150)
    
    if show_graph:
        plt.show()
    plt.close()
    
    return filename


def get_prediction_input():
    """Entrées pour une nouvelle prédiction"""
    print(f"\n{Colors.BOLD}📝 NOUVELLE PRÉDICTION{Colors.RESET}\n")
    
    ticker = input(f"  {Colors.CYAN}➤{Colors.RESET} Ticker: ").strip()
    
    print(f"\n  1. 7j   2. 30j   3. 90j   4. 180j   5. Perso")
    horizons = {1: 7, 2: 30, 3: 90, 4: 180}
    
    try:
        choice = int(input(f"  {Colors.CYAN}➤{Colors.RESET} Horizon: "))
        days = horizons.get(choice, 30)
        if choice == 5:
            days = int(input(f"  {Colors.CYAN}➤{Colors.RESET} Jours: "))
    except:
        days = 30
    
    show_graph = input(f"  {Colors.CYAN}➤{Colors.RESET} Graphique? (O/n): ").strip().lower() != 'n'
    
    return ticker, days, show_graph


def run_prediction(ticker, days, show_graph):
    """Exécute une prédiction manuelle"""
    print(f"\n{Colors.YELLOW}⏳ Analyse de {ticker.upper()}...{Colors.RESET}")
    
    current_price, volatility, drift, company_name, error = fetch_stock_data(ticker)
    
    if error:
        print(f"\n{Colors.RED}❌ Erreur: {error}{Colors.RESET}")
        return
    
    results = monte_carlo_simulation(current_price, drift, volatility, days)
    display_results(ticker, company_name, current_price, volatility, drift, days, results)
    
    df = load_history()
    prediction_id = len(df) + 1
    
    graph_file = ""
    if show_graph:
        graph_file = plot_results(ticker, current_price, days, results, prediction_id, show_graph)
    
    save_prediction(ticker, company_name, current_price, days, volatility, drift, results, graph_file, "Manuel")
    print(f"\n{Colors.GREEN}✅ Prédiction #{prediction_id} sauvegardée!{Colors.RESET}")


# =============================================================================
# MENU PRINCIPAL
# =============================================================================

def main_menu():
    print(f"""
{Colors.BOLD}  📌 MENU PRINCIPAL{Colors.RESET}

  {Colors.CYAN}─── Prédictions ───{Colors.RESET}
  1. 🔮 Nouvelle prédiction manuelle
  2. 📺 Dashboard ETF Live

  {Colors.CYAN}─── Historique ───{Colors.RESET}
  3. 📋 Historique prédictions manuelles
  4. 📊 Historique prédictions ETF
  5. 📈 Statistiques globales

  {Colors.CYAN}─── Recherche ───{Colors.RESET}
  6. 🔍 Rechercher un ticker (manuel)
  7. 🔎 Rechercher un ETF (dashboard)

  {Colors.CYAN}─── Export ───{Colors.RESET}
  8. 📤 Exporter toutes les données

  9. ❌ Quitter
""")
    return input(f"  {Colors.CYAN}➤{Colors.RESET} Choix (1-9): ").strip()


def main():
    init_folders()
    
    while True:
        clear_screen()
        print_banner()
        
        choice = main_menu()
        
        if choice == '1':
            ticker, days, show_graph = get_prediction_input()
            if ticker:
                run_prediction(ticker, days, show_graph)
            input(f"\n{Colors.YELLOW}Entrée pour continuer...{Colors.RESET}")
            
        elif choice == '2':
            etf_dashboard_menu()
            
        elif choice == '3':
            display_history_table()
            input(f"\n{Colors.YELLOW}Entrée pour continuer...{Colors.RESET}")
            
        elif choice == '4':
            display_etf_history()
            input(f"\n{Colors.YELLOW}Entrée pour continuer...{Colors.RESET}")
            
        elif choice == '5':
            display_statistics()
            input(f"\n{Colors.YELLOW}Entrée pour continuer...{Colors.RESET}")
            
        elif choice == '6':
            ticker = input(f"\n  {Colors.CYAN}➤{Colors.RESET} Ticker à rechercher: ").strip()
            df = load_history()
            filtered = df[df['ticker'].str.upper() == ticker.upper()]
            if filtered.empty:
                print(f"{Colors.YELLOW}Aucune prédiction trouvée.{Colors.RESET}")
            else:
                print(f"\n  {Colors.BOLD}Historique pour {ticker.upper()}:{Colors.RESET}\n")
                for _, row in filtered.iterrows():
                    var_color = Colors.GREEN if row['variation_prevue_pct'] >= 0 else Colors.RED
                    print(f"  #{int(row['id'])} - {row['date_prediction']}: ${row['prix_actuel']:.2f} → ${row['prix_moyen_predit']:.2f} ({var_color}{row['variation_prevue_pct']:+.2f}%{Colors.RESET})")
            input(f"\n{Colors.YELLOW}Entrée pour continuer...{Colors.RESET}")
            
        elif choice == '7':
            ticker = input(f"\n  {Colors.CYAN}➤{Colors.RESET} ETF à rechercher: ").strip()
            display_etf_ticker_history(ticker)
            input(f"\n{Colors.YELLOW}Entrée pour continuer...{Colors.RESET}")
            
        elif choice == '8':
            export_all_data()
            input(f"\n{Colors.YELLOW}Entrée pour continuer...{Colors.RESET}")
            
        elif choice == '9':
            print(f"\n{Colors.GREEN}👋 Au revoir!{Colors.RESET}\n")
            break


if __name__ == "__main__":
    main()