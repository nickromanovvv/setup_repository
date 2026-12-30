import plotly.graph_objects as go
import pandas as pd
import numpy as np
from config import TARGET_BIAS_MIN, TARGET_BIAS_MAX

# ==========================================
# ВКЛАДКА 1: Планируемый (Идеальный) сплит на уровне RU
# ==========================================
def create_ideal_chart(df, totals, selected_skus=[]):
    # ... (код из предыдущего сообщения остается без изменений) ...
    fig = go.Figure()
    # Все строки, где аналитик реально вмешивался (хоть плюс, хоть минус)
    df_overrides = df[df['FcstOverride'].fillna(0) != 0].copy()
    # Контрольная группа: где аналитик не вмешивался
    df_no_override = df[df['FcstOverride'].fillna(0) == 0].copy()
    for _, row in df_overrides.iterrows():
        is_selected = (row['*DmdUnit'] in selected_skus) if selected_skus else False
        opacity = 0.9 if is_selected else (0.05 if selected_skus else 0.4)
        width = 2.5 if is_selected else 1
        fig.add_annotation(x=row['bias_adj'], y=row['FVA_Planned'], ax=row['bias'], ay=0,
            xref='x', yref='y', axref='x', ayref='y', showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=width,
            arrowcolor='#2e7d32' if row['FVA_Planned'] > 0 else '#c62828', opacity=opacity)
    
    border_colors = ['black' if top else 'rgba(0,0,0,0)' for top in df_overrides['is_top_5']]
    sizes = np.clip(df_overrides['size_factor'] * 80 + 15, 15, 70)
    opacities = [1.0 if sku in selected_skus else 0.1 for sku in df_overrides['*DmdUnit']] if selected_skus else 0.8
    fig.add_trace(go.Scatter(x=df_overrides['bias_adj'], y=df_overrides['FVA_Planned'], mode='markers',
        marker=dict(size=sizes, color=df_overrides['color_planned'], opacity=opacities, line=dict(width=2, color=border_colors)),
        name='Planned (RU)', customdata=df_overrides[['*DmdUnit', 'art_name', 'FA_RU', 'FA_RU_adj', 'FVA_Planned']],
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>RU Base: %{customdata[2]:.1f}% ➔ RU Plan: <b>%{customdata[3]:.1f}%</b><br>Planned FVA: %{customdata[4]:.1f}%<extra></extra>"))
    fig.add_annotation(x=totals['bias_final'], y=totals['fva_planned'], ax=totals['bias_base'], ay=0,
        xref='x', yref='y', axref='x', ayref='y', showarrow=True, arrowhead=3, arrowsize=2, arrowwidth=5, arrowcolor='#6a1b9a', opacity=0.9)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', line=dict(color='#6a1b9a', width=5), name='Total Vector'))
    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1.5)
    fig.add_vline(x=0, line_dash="solid", line_color="black", line_width=1.5)
    fig.add_vrect(x0=TARGET_BIAS_MIN, x1=TARGET_BIAS_MAX, fillcolor="#e8f5e9", opacity=0.3, layer="below", line_width=1, line_dash="dot", line_color="#81c784")
    fig.update_layout(title="Projection: RU Base ➔ RU Planned", xaxis_title="Bias (%)", yaxis_title="FVA Planned (%)", height=700, template="plotly_white")
    return fig

# ==========================================
# ВКЛАДКА 2: Полный путь (Треугольники)
# ==========================================
def create_actual_chart(df, totals, selected_skus=[]):
    fig = go.Figure()
    df_overrides = df[df['FcstOverride'].fillna(0) != 0].copy()
    df_no_override = df[df['FcstOverride'].fillna(0) == 0].copy()
    # Оси
    fig.add_trace(go.Scatter(x=df_no_override['bias'], y=[0]*len(df_no_override), mode='markers',
        marker=dict(symbol='diamond', size=8, color='gray', opacity=0.6), name='Base (No Override)', hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=df_overrides['bias'], y=[0]*len(df_overrides), mode='markers',
        marker=dict(symbol='circle', size=8, color='red', opacity=0.6), name='Base (With Override)', hoverinfo='skip'))

    for _, row in df_overrides.iterrows():
        is_selected = (row['*DmdUnit'] in selected_skus) if selected_skus else False
        opacity = 1.0 if is_selected else (0.05 if selected_skus else 0.4)
        width = 3 if is_selected else 1
        
        x0, y0 = row['bias'], 0
        x1, y1 = row['bias_adj'], row['FVA_Planned']
        x2, y2 = row['bias_adj'], row['FVA_Actual']

        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color="#2e7d32", width=width, dash="dot"), opacity=opacity)
        fig.add_shape(type="line", x0=x1, y0=y1, x1=x2, y1=y2, line=dict(color="#c62828", width=width, dash="dot"), opacity=opacity)

        arrow_color = '#c62828' if y2 < 0 else '#2e7d32'
        fig.add_annotation(x=x2, y=y2, ax=x0, ay=y0, xref='x', yref='y', axref='x', ayref='y',
            showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=width, arrowcolor=arrow_color, opacity=opacity)

    border_colors = ['black' if top else 'rgba(0,0,0,0)' for top in df_overrides['is_top_5']]
    sizes = np.clip(df_overrides['size_factor'] * 80 + 15, 15, 70) 
    opacities = [1.0 if sku in selected_skus else 0.1 for sku in df_overrides['*DmdUnit']] if selected_skus else 0.85

    fig.add_trace(go.Scatter(
        x=df_overrides['bias_adj'], y=df_overrides['FVA_Actual'], mode='markers',
        marker=dict(size=sizes, color=df_overrides['color_actual'], opacity=opacities, line=dict(width=2, color=border_colors)),
        name='Actual (After Split)',
        customdata=df_overrides[['*DmdUnit', 'art_name', 'FA_RU', 'FA_RU_adj', 'FA_TC', 'FA_TC_adj', 'FVA_Planned', 'FVA_Actual', 'Incorrect_Split']],
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>%{customdata[1]}<br><br>"
            "<b>RU Level:</b> %{customdata[2]:.1f}% ➔ %{customdata[3]:.1f}% (FVA: %{customdata[6]:.1f}%)<br>"
            "<b>TC Level:</b> %{customdata[4]:.1f}% ➔ <b>%{customdata[5]:.1f}%</b> (FVA: <b>%{customdata[7]:.1f}%</b>)<br><br>"
            "Incorrect Split Penalty: <b>-%{customdata[8]:.1f}%</b><extra></extra>"
        )
    ))

    fig.add_annotation(x=totals['bias_final'], y=totals['fva_actual'], ax=totals['bias_base'], ay=0,
        xref='x', yref='y', axref='x', ayref='y', showarrow=True, arrowhead=3, arrowsize=2, arrowwidth=5, arrowcolor='#6a1b9a', opacity=0.9)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', line=dict(color='#6a1b9a', width=5), name='Total Vector (Actual)'))

    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1.5)
    fig.add_vline(x=0, line_dash="solid", line_color="black", line_width=1.5)
    fig.add_vrect(x0=TARGET_BIAS_MIN, x1=TARGET_BIAS_MAX, fillcolor="#e8f5e9", opacity=0.3, layer="below", line_width=1, line_dash="dot", line_color="#81c784")
    
    fig.update_layout(
        title="Full Journey: RU Base ➔ RU Planned ➔ TC Actual", 
        xaxis=dict(title="Bias (%)", title_font=dict(size=16), tickfont=dict(size=12)),
        yaxis=dict(title="FVA (%)", title_font=dict(size=16), tickfont=dict(size=12)),
        height=700, template="plotly_white", hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

# ==========================================
# ВКЛАДКА 3: Гантели (Топ-30)
# ==========================================
def create_dumbbell_chart(df):
    # ... (код из предыдущего сообщения остается без изменений) ...
    top30 = df.nlargest(30, 'volume').sort_values('volume', ascending=True).copy()
    fig = go.Figure()
    for _, row in top30.iterrows():
        fig.add_shape(type="line", x0=row['FA_RU'], y0=row['art_name'], x1=row['FA_RU_adj'], y1=row['art_name'], line=dict(color="#a5d6a7", width=3))
        fig.add_shape(type="line", x0=row['FA_RU_adj'], y0=row['art_name'], x1=row['FA_TC_adj'], y1=row['art_name'], line=dict(color="#ef9a9a", width=3))
    fig.add_trace(go.Scatter(x=top30['FA_RU'], y=top30['art_name'], mode='markers', marker=dict(size=10, color='#9e9e9e'), name='FA_RU (Base)'))
    fig.add_trace(go.Scatter(x=top30['FA_RU_adj'], y=top30['art_name'], mode='markers', marker=dict(size=10, color='#2e7d32'), name='FA_RU_adj (Planned)'))
    fig.add_trace(go.Scatter(x=top30['FA_TC_adj'], y=top30['art_name'], mode='markers', marker=dict(size=14, color='#c62828', symbol='diamond'), name='FA_TC_adj (Real)'))
    fig.update_layout(title="Accuracy Chain (Top 30)", xaxis_title="Forecast Accuracy (%)", yaxis_title="", height=800, template="plotly_white")
    return fig