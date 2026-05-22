import dash
from dash import dcc, html, Input, Output, State, dash_table
import pandas as pd
from datetime import datetime

def create_dash_app():
    """Создает и возвращает Dash приложение для учёта медицинских осмотров"""
    
    # Данные
    data_prediction = {'Employee_id': ['369710', '369711', '369720'], 
                       'Predicted_conclusion': [1, 0, -1]}
    df_prediction = pd.DataFrame(data_prediction)
    
    data_employees_header = {
        '369710': {
            'Имя': 'Анна',
            'Возраст': 28,
            'Пол': 'Женский',
            'Вредные и (или) опасные производственные факторы': 'Работа на высоте, работа с электрооборудованием',
            'has_all_checkups': False,
            'Должность': 'Инженер-электрик',
            'Подразделение': 'Производственный цех №3'
        },
        '369711': {
            'Имя': 'Борис',
            'Возраст': 35,
            'Пол': 'Мужской',
            'Вредные и (или) опасные производственные факторы': 'Управление тяжелой техникой',
            'has_all_checkups': True,
            'Должность': 'Машинист крана',
            'Подразделение': 'Строительный участок №2'
        },
        '369720': {
            'Имя': 'Виктория',
            'Возраст': 42,
            'Пол': 'Женский',
            'Вредные и (или) опасные производственные факторы': 'Работа с химическими веществами',
            'has_all_checkups': False,
            'Должность': 'Химик-лаборант',
            'Подразделение': 'Испытательная лаборатория'
        }
    }
    
    data_conclusions = {
        '369710': [
            ("Врач-терапевт", "Патологий не выявлено", "Дата: 15.03.2024"),
            ("Врач-хирург", "Патологий не выявлено", "Дата: 10.03.2024"),
            ("Врач-невролог", "Патологий не выявлено", "Дата: 12.03.2024"),
            ("Врач-психиатр", "Патологий не выявлено", "Дата: 14.03.2024")
        ],
        '369711': [
            ("Врач-терапевт", "Патологий не выявлено", "Дата: 20.03.2024"),
            ("Врач-хирург", "Требуется дополнительное медицинское обследование", "Дата: 18.03.2024"),
            ("Врач-офтальмолог", "Патологий не выявлено", "Дата: 19.03.2024")
        ],
        '369720': [
            ("Врач-терапевт", "Патологий не выявлено", "Дата: 22.03.2024"),
            ("Врач-невролог", "Требуется дополнительное медицинское обследование", "Дата: 21.03.2024"),
            ("Врач-психиатр", "Патологий не выявлено", "Дата: 23.03.2024")
        ],
    }
    
    # Функция для преобразования заключения в текст
    def get_conclusion_text(value):
        if value == 1:
            return "Годен к работе"
        elif value == 0:
            return "Не годен к работе"
        elif value == -1:
            return "Направить на дополнительное обследование"
        else:
            return "Не определено"
    
    # Функция для генерации PDF
    def generate_pdf_content(employee_id, comment):
        emp = data_employees_header.get(employee_id, {})
        prediction_value = df_prediction[df_prediction['Employee_id'] == employee_id]['Predicted_conclusion'].iloc[0]
        
        # Используем текстовое представление для заключения
        conclusion_text = get_conclusion_text(prediction_value)
        
        if prediction_value == 1:
            status_color = "#27ae60"
            bg_color = "#d5f4e6"
        elif prediction_value == 0:
            status_color = "#e74c3c"
            bg_color = "#fde2e2"
        elif prediction_value == -1:
            status_color = "#f39c12"
            bg_color = "#fef9e7"
        else:
            status_color = "#27ae60"
            bg_color = "#d5f4e6"
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Заключение по результатам медицинского осмотра</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; padding: 20px; }}
                .header {{ text-align: center; margin-bottom: 30px; border-bottom: 2px solid #333; padding-bottom: 10px; }}
                .title {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
                .subtitle {{ font-size: 16px; color: #666; margin-top: 5px; }}
                .info-block {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                .info-row {{ margin: 10px 0; }}
                .label {{ font-weight: bold; display: inline-block; width: 200px; }}
                .conclusion {{ margin: 20px 0; padding: 15px; background-color: {bg_color}; border-left: 4px solid {status_color}; }}
                .conclusion-text {{ font-size: 18px; font-weight: bold; color: {status_color}; }}
                .comment {{ margin: 20px 0; padding: 15px; background-color: #f8f9fa; border-left: 4px solid #3498db; }}
                .footer {{ margin-top: 40px; text-align: center; font-size: 12px; color: #999; border-top: 1px solid #ddd; padding-top: 20px; }}
                .signature {{ margin-top: 30px; display: flex; justify-content: space-between; }}
            </style>
        </head>
        <body>
            <div class="header">
                <div class="title">Заключение №{datetime.now().strftime('%Y%m%d%H%M%S')}</div>
                <div class="subtitle">по результатам обязательного предварительного (периодического) медицинского осмотра работника</div>
                <div class="subtitle">Дата: {datetime.now().strftime('%d.%m.%Y %H:%M')}</div>
            </div>
            <div class="info-block">
                <div class="info-row"><span class="label">Табельный номер:</span> {employee_id}</div>
                <div class="info-row"><span class="label">ФИО:</span> {emp.get('Имя', 'Не указано')}</div>
                <div class="info-row"><span class="label">Возраст:</span> {emp.get('Возраст', 'Не указан')} лет</div>
                <div class="info-row"><span class="label">Пол:</span> {emp.get('Пол', 'Не указан')}</div>
                <div class="info-row"><span class="label">Должность:</span> {emp.get('Должность', 'Не указана')}</div>
                <div class="info-row"><span class="label">Подразделение:</span> {emp.get('Подразделение', 'Не указано')}</div>
            </div>
            <div class="conclusion">
                <div class="conclusion-text">Результаты медицинского осмотра: {conclusion_text}</div>
                <div style="margin-top: 10px;">Основание: Приказ Минздрава РФ от 28.01.2021 N 29н</div>
            </div>
            <div class="comment">
                <strong>Примечание председателя врачебной комиссии:</strong><br>
                {comment if comment else "Без примечаний"}
            </div>
            <div class="signature">
                <div>______________________<br>Председатель врачебной комиссии</div>
                <div>______________________<br>Член врачебной комиссии</div>
            </div>
            <div class="footer">
                Заключение оформлено в соответствии с Приказом Минздрава РФ от 28.01.2021 N 29н
            </div>
        </body>
        </html>
        """
        return html_content
    
    # Создание приложения
    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    
    # Создание таблицы с чекбоксами и статусом видимости
    def create_selection_table(dataframe, hidden_ids=None):
        """Создает таблицу с чекбоксами для множественного выбора"""
        if hidden_ids is None:
            hidden_ids = []
            
        df_display = dataframe.copy()
        # Добавляем текстовое представление заключения
        df_display['Заключение'] = df_display['Predicted_conclusion'].apply(get_conclusion_text)
        
        # Создаем данные с чекбоксами и флагом видимости
        table_data = []
        for idx, row in df_display.iterrows():
            # Если ID в списке скрытых, пропускаем добавление в таблицу
            if row['Employee_id'] in hidden_ids:
                continue
                
            row_data = {
                'Выбрать': '[ ] ',
                'Employee_id': row['Employee_id'],
                'Имя': data_employees_header.get(row['Employee_id'], {}).get('Имя', 'Неизвестно'),
                'Заключение': row['Заключение'],
                'Predicted_conclusion': row['Predicted_conclusion']
            }
            table_data.append(row_data)
        
        if not table_data:
            return html.Div("Нет отображаемых сотрудников", 
                          style={'textAlign': 'center', 'padding': '50px', 'color': '#666', 'fontSize': '18px'})
        
        return dash_table.DataTable(
            id='selection-table',
            columns=[
                {'name': 'Выбрать', 'id': 'Выбрать', 'presentation': 'markdown'},
                {'name': 'ID пациента', 'id': 'Employee_id'},
                {'name': 'Имя', 'id': 'Имя'},
                {'name': 'Заключение', 'id': 'Заключение'}
            ],
            data=table_data,
            style_table={'overflowX': 'auto', 'marginTop': '10px'},
            style_cell={'padding': '10px', 'textAlign': 'left', 'fontFamily': 'Arial, sans-serif'},
            style_header={'backgroundColor': '#2c3e50', 'color': 'white', 'fontWeight': 'bold'},
            style_data_conditional=[
                {
                    'if': {'filter_query': '{Заключение} = "Годен к работе"'},
                    'backgroundColor': '#d5f4e6',
                    'color': '#27ae60'
                },
                {
                    'if': {'filter_query': '{Заключение} = "Не годен к работе"'},
                    'backgroundColor': '#fde2e2',
                    'color': '#e74c3c'
                },
                {
                    'if': {'filter_query': '{Заключение} = "Направить на дополнительное обследование"'},
                    'backgroundColor': '#fef9e7',
                    'color': '#f39c12'
                },
                {
                    'if': {'row_index': 'odd'},
                    'backgroundColor': 'rgb(248, 248, 248)'
                }
            ],
            markdown_options={'html': True}
        )
    
    # ПОЛНЫЙ LAYOUT
    app.layout = html.Div([
        html.H1("Система учёта обязательных предварительных и периодических медицинских осмотров работников", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '30px'}),
        
        # Вкладки для переключения между режимами
        dcc.Tabs(id='main-tabs', value='selection', children=[
            dcc.Tab(label='Массовое согласование', value='selection', style={'fontWeight': 'bold'}),
            dcc.Tab(label='Детальный просмотр сотрудника', value='detail', style={'fontWeight': 'bold'})
        ], style={'marginBottom': '20px'}),
        
        # Кнопка для показа скрытых записей
        html.Div([
            html.Button(
                "🔄 Показать все записи",
                id='show-all-button',
                n_clicks=0,
                style={
                    'backgroundColor': '#3498db',
                    'color': 'white',
                    'fontSize': '14px',
                    'padding': '8px 16px',
                    'border': 'none',
                    'borderRadius': '5px',
                    'cursor': 'pointer',
                    'marginBottom': '20px'
                }
            )
        ], style={'textAlign': 'right'}),
        
        # Режим массового согласования
        html.Div(id='selection-mode', children=[
            html.H3("Список сотрудников для согласования", style={'color': '#3498db'}),
            # Контейнер для таблицы
            html.Div(id='selection-table-container'),
            
            html.Div([
                html.Button(
                    "✅ Согласовать выделенных",
                    id='approve-selected-button',
                    n_clicks=0,
                    style={
                        'backgroundColor': '#27ae60',
                        'color': 'white',
                        'fontSize': '16px',
                        'padding': '10px 20px',
                        'border': 'none',
                        'borderRadius': '5px',
                        'cursor': 'pointer',
                        'marginRight': '10px',
                        'fontWeight': 'bold'
                    }
                ),
                html.Button(
                    "❌ Не согласовать выделенных",
                    id='reject-selected-button',
                    n_clicks=0,
                    style={
                        'backgroundColor': '#e74c3c',
                        'color': 'white',
                        'fontSize': '16px',
                        'padding': '10px 20px',
                        'border': 'none',
                        'borderRadius': '5px',
                        'cursor': 'pointer',
                        'fontWeight': 'bold'
                    }
                ),
            ], style={'textAlign': 'center', 'marginTop': '30px', 'marginBottom': '20px'}),
            
            html.Div(id='selection-status', style={'textAlign': 'center', 'marginTop': '10px', 'color': '#666'}),
            html.Div(id='hidden-count', style={'textAlign': 'center', 'marginTop': '5px', 'color': '#999', 'fontSize': '12px'})
        ]),
        
        # Режим детального просмотра
        html.Div(id='detail-mode', style={'display': 'none'}, children=[
            # Выбор сотрудника
            html.Div([
                html.Label("Выберите работника:", style={'fontSize': '18px', 'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='employee-selector',
                    options=[{'label': f"{emp_id} - {data_employees_header.get(emp_id, {}).get('Имя', 'Unknown')}", 
                             'value': emp_id} 
                            for emp_id in df_prediction['Employee_id']],
                    value=df_prediction['Employee_id'].iloc[0],
                    clearable=False,
                    style={'width': '50%', 'marginTop': '10px'}
                ),
            ], style={'marginBottom': '30px', 'padding': '20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '10px'}),
            
            html.Hr(),
            
            # Сведения о работнике
            html.Div([
                html.H3("Сведения о работнике", style={'color': '#3498db'}),
                html.Div(id='employee-header')
            ], style={'marginBottom': '20px'}),
            
            # Предупреждения
            html.Div(id='warnings-section', style={'marginBottom': '20px'}),
            
            # Заключение по результатам медицинского осмотра
            html.Div([
                html.H3("Заключение по результатам медицинского осмотра", style={'color': '#3498db'}),
                html.Div(id='conclusion-output')
            ], style={'marginBottom': '20px'}),
            
            # Таблица врачей
            html.Div([
                html.H3("Заключения врачей-специалистов", style={'color': '#2ecc71'}),
                html.Div(id='conclusion-table')
            ], style={'marginBottom': '30px'}),
            
            # Кнопка согласования
            html.Div([
                html.Button(
                    "Утвердить заключение врачебной комиссии",
                    id='approve-button',
                    n_clicks=0,
                    style={
                        'backgroundColor': '#27ae60',
                        'color': 'white',
                        'fontSize': '18px',
                        'padding': '12px 24px',
                        'border': 'none',
                        'borderRadius': '8px',
                        'cursor': 'pointer',
                        'fontWeight': 'bold'
                    }
                ),
            ], style={'textAlign': 'center', 'marginBottom': '30px'}),
        ]),
        
        # Модальное окно для массового согласования
        html.Div(
            id='mass-modal',
            style={'display': 'none'},
            children=[
                html.Div(
                    style={
                        'backgroundColor': 'white',
                        'padding': '30px',
                        'borderRadius': '10px',
                        'width': '600px',
                        'maxWidth': '90%',
                        'boxShadow': '0 4px 6px rgba(0,0,0,0.1)',
                        'maxHeight': '80vh',
                        'overflowY': 'auto'
                    },
                    children=[
                        html.H3("Массовое согласование сотрудников", 
                               style={'marginBottom': '20px', 'color': '#2c3e50'}),
                        
                        html.Div(id='mass-modal-employees-list', 
                                style={'marginBottom': '20px', 'padding': '10px', 
                                       'backgroundColor': '#f8f9fa', 'borderRadius': '5px'}),
                        
                        html.Label("Общий комментарий для всех сотрудников:", 
                                  style={'fontWeight': 'bold'}),
                        dcc.Textarea(
                            id='mass-comment-input',
                            placeholder="Введите общий комментарий для всех согласуемых сотрудников...",
                            style={
                                'width': '100%',
                                'height': '100px',
                                'marginTop': '10px',
                                'marginBottom': '20px',
                                'padding': '10px',
                                'borderRadius': '5px',
                                'border': '1px solid #ddd'
                            }
                        ),
                        
                        html.Div([
                            html.Button(
                                "✅ Согласовать и сформировать PDF для всех",
                                id='mass-approve-button',
                                n_clicks=0,
                                style={
                                    'backgroundColor': '#27ae60',
                                    'color': 'white',
                                    'padding': '10px 20px',
                                    'border': 'none',
                                    'borderRadius': '5px',
                                    'cursor': 'pointer',
                                    'marginRight': '10px',
                                    'fontWeight': 'bold'
                                }
                            ),
                            html.Button(
                                "❌ Отмена",
                                id='close-mass-modal-button',
                                style={
                                    'backgroundColor': '#95a5a6',
                                    'color': 'white',
                                    'padding': '10px 20px',
                                    'border': 'none',
                                    'borderRadius': '5px',
                                    'cursor': 'pointer'
                                }
                            )
                        ], style={'display': 'flex', 'justifyContent': 'flex-end'})
                    ]
                )
            ]
        ),
        
        # Старое модальное окно для одного сотрудника
        html.Div(
            id='modal',
            style={'display': 'none'},
            children=[
                html.Div(
                    style={
                        'backgroundColor': 'white',
                        'padding': '30px',
                        'borderRadius': '10px',
                        'width': '500px',
                        'maxWidth': '90%',
                        'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'
                    },
                    children=[
                        html.H3("Утверждение заключения врачебной комиссии", 
                               style={'marginBottom': '20px', 'color': '#2c3e50'}),
                        html.Label("Примечание председателя врачебной комиссии:", 
                                  style={'fontWeight': 'bold'}),
                        dcc.Textarea(
                            id='comment-input',
                            placeholder="Введите ваш комментарий здесь...",
                            style={
                                'width': '100%',
                                'height': '100px',
                                'marginTop': '10px',
                                'marginBottom': '20px',
                                'padding': '10px',
                                'borderRadius': '5px',
                                'border': '1px solid #ddd'
                            }
                        ),
                        html.Div([
                            html.Button(
                                "Направить заключение на печать",
                                id='print-pdf-button',
                                n_clicks=0,
                                style={
                                    'backgroundColor': '#3498db',
                                    'color': 'white',
                                    'padding': '10px 20px',
                                    'border': 'none',
                                    'borderRadius': '5px',
                                    'cursor': 'pointer',
                                    'marginRight': '10px'
                                }
                            ),
                            html.Button(
                                "Закрыть",
                                id='close-modal-button',
                                style={
                                    'backgroundColor': '#95a5a6',
                                    'color': 'white',
                                    'padding': '10px 20px',
                                    'border': 'none',
                                    'borderRadius': '5px',
                                    'cursor': 'pointer'
                                }
                            )
                        ], style={'display': 'flex', 'justifyContent': 'flex-end'})
                    ]
                )
            ]
        ),
        
        dcc.Download(id='download-pdf'),
        dcc.Download(id='mass-download-pdf'),
        dcc.Store(id='current-employee-id'),
        dcc.Store(id='current-comment'),
        dcc.Store(id='employees-data-store', data=df_prediction.to_dict('records')),
        dcc.Store(id='hidden-employees-store', data=[]),
        dcc.Store(id='selected-employees-store', data=[]),  # Хранилище для выбранных сотрудников
    ])
    
    # ПОЛНЫЕ CALLBACK'и
    
    # Callback для переключения между режимами
    @app.callback(
        [Output('selection-mode', 'style'),
         Output('detail-mode', 'style')],
        Input('main-tabs', 'value')
    )
    def switch_mode(tab_value):
        if tab_value == 'selection':
            return {'display': 'block'}, {'display': 'none'}
        else:
            return {'display': 'none'}, {'display': 'block'}
    
    # Callback для инициализации и обновления таблицы
    @app.callback(
        Output('selection-table-container', 'children'),
        [Input('employees-data-store', 'data'),
         Input('hidden-employees-store', 'data'),
         Input('show-all-button', 'n_clicks')]
    )
    def update_selection_table(stored_data, hidden_ids, show_clicks):
        """Обновляет таблицу при изменении данных или скрытых ID"""
        df = pd.DataFrame(stored_data)
        return create_selection_table(df, hidden_ids)
    
    # Callback для отображения количества скрытых записей
    @app.callback(
        Output('hidden-count', 'children'),
        Input('hidden-employees-store', 'data')
    )
    def update_hidden_count(hidden_ids):
        if hidden_ids and len(hidden_ids) > 0:
            return f"📁 Скрыто записей: {len(hidden_ids)}"
        return "📁 Нет скрытых записей"
    
    # Callback для переключения чекбоксов
    @app.callback(
        Output('selection-table', 'data'),
        Input('selection-table', 'active_cell'),
        State('selection-table', 'data'),
        prevent_initial_call=True
    )
    def toggle_checkbox(active_cell, data):
        if active_cell is None or data is None:
            return dash.no_update
        
        if active_cell['column_id'] == 'Выбрать':
            row_idx = active_cell['row']
            current_value = data[row_idx]['Выбрать']
            
            if '[x]' in current_value.lower():
                data[row_idx]['Выбрать'] = '[ ] '
            else:
                data[row_idx]['Выбрать'] = '[x] '
            
            return data
        
        return dash.no_update
    
    # Callback для подготовки массового согласования
    @app.callback(
        [Output('mass-modal', 'style'),
         Output('selected-employees-store', 'data'),
         Output('mass-modal-employees-list', 'children')],
        [Input('approve-selected-button', 'n_clicks'),
         Input('close-mass-modal-button', 'n_clicks')],
        [State('selection-table', 'data'),
         State('mass-modal', 'style')],
        prevent_initial_call=True
    )
    def prepare_mass_approval(approve_clicks, close_clicks, table_data, current_style):
        ctx = dash.callback_context
        if not ctx.triggered or table_data is None:
            return {'display': 'none'}, [], ""
        
        button_id = ctx.triggered[0]['prop_id'].split('.')[0]
        
        if button_id == 'approve-selected-button' and approve_clicks > 0:
            # Получаем выбранных сотрудников
            selected_employees = []
            for row in table_data:
                if '[x]' in row.get('Выбрать', ''):
                    selected_employees.append({
                        'id': row['Employee_id'],
                        'name': row['Имя'],
                        'conclusion': row['Заключение']
                    })
            
            if not selected_employees:
                return {'display': 'none'}, [], ""
            
            # Создаем список сотрудников для отображения в модальном окне
            employees_list = html.Div([
                html.Strong(f"Выбрано сотрудников: {len(selected_employees)}", 
                           style={'display': 'block', 'marginBottom': '10px'}),
                html.Ul([
                    html.Li(f"{emp['id']} - {emp['name']} ({emp['conclusion']})")
                    for emp in selected_employees
                ], style={'marginLeft': '20px', 'marginBottom': '10px'})
            ])
            
            return {
                'display': 'flex', 
                'position': 'fixed', 
                'top': 0, 
                'left': 0, 
                'width': '100%', 
                'height': '100%', 
                'backgroundColor': 'rgba(0,0,0,0.5)',
                'zIndex': 1000, 
                'justifyContent': 'center', 
                'alignItems': 'center'
            }, selected_employees, employees_list
        
        elif button_id == 'close-mass-modal-button':
            return {'display': 'none'}, [], ""
        
        return current_style or {'display': 'none'}, [], ""
    
    # Callback для массового согласования и генерации PDF
    @app.callback(
        [Output('mass-download-pdf', 'data'),
         Output('hidden-employees-store', 'data'),
         Output('selection-status', 'children'),
         Output('mass-modal', 'style', allow_duplicate=True)],
        Input('mass-approve-button', 'n_clicks'),
        [State('selected-employees-store', 'data'),
         State('mass-comment-input', 'value'),
         State('hidden-employees-store', 'data')],
        prevent_initial_call=True
    )
    def mass_approve_and_generate(n_clicks, selected_employees, comment, current_hidden_ids):
        if n_clicks == 0 or not selected_employees:
            return None, current_hidden_ids, "", {'display': 'none'}
        
        # Создаем ZIP-архив с PDF файлами для всех выбранных сотрудников
        import zipfile
        import io
        import base64
        
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for emp in selected_employees:
                employee_id = emp['id']
                html_content = generate_pdf_content(employee_id, comment or "")
                filename = f"zaklyuchenie_{employee_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                zip_file.writestr(filename, html_content)
        
        zip_buffer.seek(0)
        
        # Добавляем выбранных сотрудников в список скрытых
        new_hidden_ids = list(set(current_hidden_ids + [emp['id'] for emp in selected_employees]))
        
        status_message = f"✅ Сформировано {len(selected_employees)} заключений в ZIP-архиве. Сотрудники скрыты из таблицы."
        
        # Создаем содержимое ZIP-файла для скачивания
        zip_content = base64.b64encode(zip_buffer.getvalue()).decode()
        
        return {
            'content': zip_content,
            'filename': f'zaklyucheniya_{datetime.now().strftime("%Y%m%d_%H%M%S")}.zip',
            'type': 'application/zip',
            'base64': True
        }, new_hidden_ids, status_message, {'display': 'none'}
    
    # Callback для кнопки "Показать все"
    @app.callback(
        Output('hidden-employees-store', 'data', allow_duplicate=True),
        Input('show-all-button', 'n_clicks'),
        prevent_initial_call=True
    )
    def show_all_records(n_clicks):
        """Очищает список скрытых записей"""
        if n_clicks > 0:
            return []
        return dash.no_update
    
    # Callback для обработки отклонения (просто скрываем)
    @app.callback(
        [Output('hidden-employees-store', 'data', allow_duplicate=True),
         Output('selection-status', 'children', allow_duplicate=True)],
        Input('reject-selected-button', 'n_clicks'),
        [State('selection-table', 'data'),
         State('hidden-employees-store', 'data')],
        prevent_initial_call=True
    )
    def reject_selected(reject_clicks, table_data, current_hidden_ids):
        if reject_clicks == 0 or table_data is None:
            return current_hidden_ids, ""
        
        # Получаем выбранных сотрудников
        selected_ids = []
        for row in table_data:
            if '[x]' in row.get('Выбрать', ''):
                selected_ids.append(row['Employee_id'])
        
        if not selected_ids:
            return current_hidden_ids, "⚠️ Не выбрано ни одного сотрудника"
        
        # Добавляем выбранных в список скрытых
        new_hidden_ids = list(set(current_hidden_ids + selected_ids))
        status_message = f"❌ {len(selected_ids)} сотрудников отклонены и скрыты из таблицы"
        
        return new_hidden_ids, status_message
    
    # Callback для сведений о работнике
    @app.callback(
        Output('employee-header', 'children'),
        Input('employee-selector', 'value')
    )
    def update_header(employee_id):
        if employee_id not in data_employees_header:
            return html.Div("Нет данных о работнике")
        
        emp = data_employees_header[employee_id]
        return html.Div([
            html.Div(f"ФИО: {emp.get('Имя', 'Не указано')}"),
            html.Div(f"Возраст: {emp.get('Возраст', 'Не указан')}"),
            html.Div(f"Пол: {emp.get('Пол', 'Не указан')}"),
            html.Div(f"Должность: {emp.get('Должность', 'Не указана')}"),
            html.Div(f"Подразделение: {emp.get('Подразделение', 'Не указано')}"),
            html.Div(f"Вредные и (или) опасные производственные факторы: {emp.get('Вредные и (или) опасные производственные факторы', 'Не указаны')}")
        ], style={'padding': '15px', 'backgroundColor': '#e8f4f8', 'borderRadius': '10px'})
    
    # Callback для предупреждений
    @app.callback(
        Output('warnings-section', 'children'),
        Input('employee-selector', 'value')
    )
    def update_warnings(employee_id):
        if employee_id not in data_employees_header:
            return html.Div()
        
        emp = data_employees_header[employee_id]
        
        if not emp.get('has_all_checkups', True):
            return html.Div(
                "⚠️ Медицинский осмотр не пройден в полном объеме. Требуется дополнительное медицинское обследование в соответствии с п. 14 Порядка.",
                style={'padding': '15px', 'backgroundColor': '#fde2e2', 
                       'borderRadius': '8px', 'color': '#e74c3c', 'fontWeight': 'bold'}
            )
        else:
            return html.Div(
                "✅ Медицинский осмотр пройден в полном объеме",
                style={'padding': '15px', 'backgroundColor': '#d5f4e6', 
                       'borderRadius': '8px', 'color': '#27ae60', 'fontWeight': 'bold'}
            )
    
    # Callback для заключения
    @app.callback(
        Output('conclusion-output', 'children'),
        Input('employee-selector', 'value')
    )
    def update_conclusion(employee_id):
        if employee_id is None:
            return html.Div("Выберите работника")
            
        value = df_prediction[df_prediction['Employee_id'] == employee_id]['Predicted_conclusion'].iloc[0]
        conclusion = get_conclusion_text(value)
        
        # Определяем цвет в зависимости от заключения
        if value == 1:
            color = "#27ae60"
        elif value == 0:
            color = "#e74c3c"
        else:
            color = "#f39c12"
        
        return html.Div([
            html.Strong("Заключение: ", style={'fontSize': '18px'}),
            html.Span(conclusion, style={'fontSize': '32px', 'fontWeight': 'bold', 'color': color, 'marginLeft': '10px'})
        ], style={'padding': '20px', 'backgroundColor': '#f0f0f0', 'borderRadius': '10px'})
    
    # Callback для таблицы врачей
    @app.callback(
        Output('conclusion-table', 'children'),
        Input('employee-selector', 'value')
    )
    def update_table(employee_id):
        if employee_id in data_conclusions:
            df_table = pd.DataFrame(
                data_conclusions[employee_id], 
                columns=['Врач-специалист', 'Заключение врача-специалиста', 'Дата проведения осмотра']
            )
            return dash_table.DataTable(
                data=df_table.to_dict('records'),
                columns=[{'name': col, 'id': col} for col in df_table.columns],
                style_table={'overflowX': 'auto', 'marginTop': '10px'},
                style_cell={'padding': '10px', 'textAlign': 'left'},
                style_header={'backgroundColor': '#2ecc71', 'color': 'white', 'fontWeight': 'bold'},
                style_data_conditional=[
                    {
                        'if': {'filter_query': '{Заключение врача-специалиста} contains "Требуется"'},
                        'backgroundColor': '#fde2e2',
                        'color': '#e74c3c'
                    }
                ]
            )
        return html.Div("Нет данных о заключениях врачей-специалистов", 
                       style={'padding': '20px', 'textAlign': 'center'})
    
    # Callback для модального окна (одиночное согласование)
    @app.callback(
        Output('modal', 'style'),
        Output('current-employee-id', 'data'),
        Input('approve-button', 'n_clicks'),
        Input('close-modal-button', 'n_clicks'),
        State('modal', 'style'),
        State('employee-selector', 'value'),
        prevent_initial_call=True
    )
    def toggle_modal(approve_clicks, close_clicks, current_style, employee_id):
        ctx = dash.callback_context
        if not ctx.triggered:
            return {'display': 'none'}, employee_id
        
        button_id = ctx.triggered[0]['prop_id'].split('.')[0]
        
        if button_id == 'approve-button' and approve_clicks > 0:
            return {'display': 'flex', 'position': 'fixed', 'top': 0, 'left': 0, 
                    'width': '100%', 'height': '100%', 'backgroundColor': 'rgba(0,0,0,0.5)',
                    'zIndex': 1000, 'justifyContent': 'center', 'alignItems': 'center'}, employee_id
        elif button_id == 'close-modal-button':
            return {'display': 'none'}, employee_id
        
        return current_style or {'display': 'none'}, employee_id
    
    # Callback для генерации PDF (одиночный)
    @app.callback(
        Output('download-pdf', 'data'),
        Input('print-pdf-button', 'n_clicks'),
        State('current-employee-id', 'data'),
        State('comment-input', 'value'),
        prevent_initial_call=True
    )
    def generate_pdf_single(n_clicks, employee_id, comment):
        if n_clicks > 0 and employee_id:
            html_content = generate_pdf_content(employee_id, comment or "")
            return dict(
                content=html_content,
                filename=f"zaklyuchenie_{employee_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                type="text/html"
            )
        return None
    
    # Callback для закрытия модального окна после печати (одиночный)
    @app.callback(
        Output('modal', 'style', allow_duplicate=True),
        Input('print-pdf-button', 'n_clicks'),
        State('modal', 'style'),
        prevent_initial_call=True
    )
    def close_modal_after_print(n_clicks, current_style):
        if n_clicks > 0:
            return {'display': 'none'}
        return current_style or {'display': 'none'}
    
    return app