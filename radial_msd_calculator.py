"""
===============================================
CALCULADORA DE MEAN SEGMENT DEPTH (MSD) RADIAL
Para datos de perfilometría Gocator en muestras circulares
===============================================

Autor: GitHub Copilot
Descripción: Calcula MSD en múltiples direcciones radiales (diámetros)
de una muestra circular de 100 mm de diámetro.

Estructura esperada del Excel:
- Filas: Valores Y (de -74.95 a 74.95 con paso 0.1)
- Columnas: Valores X (de -87.361 a 63.216 con paso 0.4390)
- Valores: Z (profundidad)
- Vacíos: Celdas vacías (NaN) fuera del círculo
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d
import warnings

warnings.filterwarnings('ignore')


class RadialMSDCalculator:
    """Calcula MSD en direcciones radiales de muestras circulares"""
    
    def __init__(self, excel_path, diameter_mm=100, x_step=0.4390, y_step=0.1):
        """
        Inicializa el calculador
        
        Parameters:
        -----------
        excel_path : str
            Ruta al archivo Excel con datos Gocator
        diameter_mm : float
            Diámetro de la muestra en mm (default: 100 mm = 10 cm)
        x_step : float
            Paso en X (default: 0.4390)
        y_step : float
            Paso en Y (default: 0.1)
        """
        self.diameter_mm = diameter_mm
        self.radius_mm = diameter_mm / 2
        self.x_step = x_step
        self.y_step = y_step
        self.baseline = None
        
        print("📂 Cargando archivo Excel...")
        self.df = pd.read_excel(excel_path, header=None)
        self.Z = self.df.values.astype(float)
        
        # Configurar coordenadas
        self._setup_coordinates()
        
        print(f"✓ Datos cargados: {self.Z.shape}")
        print(f"✓ Puntos válidos: {np.sum(~np.isnan(self.Z))}")
    
    def _setup_coordinates(self):
        """Genera vectores X e Y basados en los parámetros Gocator"""
        # X: de -87.361 a 63.216 con paso 0.4390
        self.X = np.arange(-87.361, 63.216 + self.x_step/2, self.x_step)
        
        # Y: de -74.95 a 74.95 con paso 0.1
        self.Y = np.arange(-74.95, 74.95 + self.y_step/2, self.y_step)
        
        print(f"\n📊 Coordenadas:")
        print(f"   X: {len(self.X)} puntos ({self.X[0]:.3f} a {self.X[-1]:.3f})")
        print(f"   Y: {len(self.Y)} puntos ({self.Y[0]:.3f} a {self.Y[-1]:.3f})")
        
        # Crear mesh grid para cálculos
        self.YY, self.XX = np.meshgrid(self.Y, self.X, indexing='ij')
    
    def set_baseline(self, method='max'):
        """
        Define la línea de referencia (datum)
        
        Parameters:
        -----------
        method : str
            'max' : Z máximo (superficie nominal)
            'mean' : Z promedio de puntos válidos
            float : valor específico
        """
        if method == 'max':
            self.baseline = np.nanmax(self.Z)
        elif method == 'mean':
            self.baseline = np.nanmean(self.Z)
        else:
            self.baseline = float(method)
        
        print(f"\n📍 Baseline establecido: {self.baseline:.6f} mm")
    
    def _extract_radial_profile(self, angle_deg, num_points=1000):
        """
        Extrae un perfil radial en una dirección específica
        
        Parameters:
        -----------
        angle_deg : float
            Ángulo en grados (0=derecha, 90=arriba)
        num_points : int
            Puntos de interpolación en el diámetro
        
        Returns:
        --------
        distance : array
            Distancia desde el centro (-radius a +radius)
        profile : array
            Valores Z interpolados
        valid : array
            Máscara de puntos válidos (dentro del círculo)
        """
        # Convertir ángulo a radianes
        angle_rad = np.radians(angle_deg)
        
        # Generar distancias desde -radius a +radius
        distance = np.linspace(-self.radius_mm, self.radius_mm, num_points)
        
        # Calcular coordenadas X, Y en esa dirección
        x_radial = distance * np.cos(angle_rad)
        y_radial = distance * np.sin(angle_rad)
        
        # Interpolar Z en esas coordenadas
        profile = self._interpolate_z(x_radial, y_radial)
        
        # Máscara: puntos dentro del círculo (radio = 50 mm)
        valid = np.sqrt(x_radial**2 + y_radial**2) <= self.radius_mm
        
        return distance, profile, valid
    
    def _interpolate_z(self, x, y):
        """
        Interpola valores Z en coordenadas (x, y) arbitrarias
        
        Parameters:
        -----------
        x, y : array
            Coordenadas donde interpolar
        
        Returns:
        --------
        z_interp : array
            Valores Z interpolados
        """
        # Máscara de puntos válidos
        valid_mask = ~np.isnan(self.Z)
        
        if not valid_mask.any():
            return np.full_like(x, np.nan, dtype=float)
        
        # Puntos válidos para interpolación
        x_valid = self.XX[valid_mask]
        y_valid = self.YY[valid_mask]
        z_valid = self.Z[valid_mask]
        
        # Interpolar usando método cúbico
        try:
            f = interpolate.griddata(
                (x_valid, y_valid), z_valid,
                (x, y),
                method='cubic',
                fill_value=np.nan
            )
        except:
            # Fallback a método lineal si cubic falla
            f = interpolate.griddata(
                (x_valid, y_valid), z_valid,
                (x, y),
                method='linear',
                fill_value=np.nan
            )
        
        return f
    
    def calculate_msd_single_angle(self, angle_deg, smooth=True):
        """
        Calcula MSD para un ángulo específico
        
        Parameters:
        -----------
        angle_deg : float
            Ángulo en grados
        smooth : bool
            Aplicar suavizado gaussiano al perfil
        
        Returns:
        --------
        msd : float
            Mean Segment Depth en mm
        """
        distance, profile, valid = self._extract_radial_profile(angle_deg)
        
        # Filtrar solo puntos válidos (dentro del círculo)
        profile_valid = profile[valid]
        
        if np.isnan(profile_valid).all():
            return np.nan
        
        # Remover NaN restantes
        profile_clean = profile_valid[~np.isnan(profile_valid)]
        
        if len(profile_clean) == 0:
            return np.nan
        
        # Suavizado opcional
        if smooth and len(profile_clean) > 5:
            profile_clean = gaussian_filter1d(profile_clean, sigma=1.5)
        
        # Calcular profundidades (baseline - Z)
        depths = self.baseline - profile_clean
        
        # Solo depresiones (valores positivos)
        depths_positive = depths[depths > 0]
        
        if len(depths_positive) == 0:
            return 0.0
        
        # MSD = promedio de profundidades
        msd = np.mean(depths_positive)
        
        return msd
    
    def calculate_msd_all_angles(self, angle_step=5):
        """
        Calcula MSD para múltiples ángulos
        
        Parameters:
        -----------
        angle_step : float
            Paso entre ángulos en grados (default: 5°)
        
        Returns:
        --------
        df : DataFrame
            Tabla con ángulo y MSD correspondiente
        """
        angles = np.arange(0, 180, angle_step)
        msd_values = []
        
        print(f"\n🔄 Calculando MSD para {len(angles)} ángulos...")
        
        for angle in angles:
            msd = self.calculate_msd_single_angle(angle)
            msd_values.append({'Ángulo (°)': angle, 'MSD (mm)': msd})
            
            if angle % 30 == 0:
                print(f"   ✓ {angle}° completado: MSD = {msd:.6f} mm")
        
        df = pd.DataFrame(msd_values)
        
        # Estadísticas
        valid_msd = df['MSD (mm)'].dropna()
        print(f"\n📈 Estadísticas:")
        print(f"   MSD Promedio: {valid_msd.mean():.6f} mm")
        print(f"   MSD Máximo: {valid_msd.max():.6f} mm")
        print(f"   MSD Mínimo: {valid_msd.min():.6f} mm")
        print(f"   Desv. Estándar: {valid_msd.std():.6f} mm")
        
        return df
    
    def plot_radial_profiles(self, angles=[0, 45, 90, 135], figsize=(14, 10)):
        """
        Grafica perfiles radiales en ángulos específicos
        
        Parameters:
        -----------
        angles : list
            Ángulos a visualizar
        figsize : tuple
            Tamaño de la figura
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
        
        for idx, angle in enumerate(angles):
            if idx < len(axes):
                ax = axes[idx]
                
                distance, profile, valid = self._extract_radial_profile(angle)
                
                # Graficar
                ax.plot(distance[valid], profile[valid], 'b-', linewidth=2, label='Perfil')
                ax.axhline(y=self.baseline, color='r', linestyle='--', linewidth=1.5, label='Baseline')
                
                # Sombrear depresiones
                profile_filled = profile[valid].copy()
                depths = self.baseline - profile_filled
                ax.fill_between(distance[valid], self.baseline, profile_filled, 
                               where=(depths > 0), alpha=0.3, color='red', label='Depresiones')
                
                msd = self.calculate_msd_single_angle(angle)
                
                ax.set_xlabel('Distancia desde centro (mm)', fontsize=10)
                ax.set_ylabel('Profundidad Z (mm)', fontsize=10)
                ax.set_title(f'Ángulo {angle}° | MSD = {msd:.6f} mm', fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3)
                ax.legend(loc='best', fontsize=9)
        
        # Ocultar ejes no usados
        for idx in range(len(angles), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('radial_profiles.png', dpi=150, bbox_inches='tight')
        print("\n✓ Gráfico guardado: radial_profiles.png")
        plt.show()
    
    def plot_msd_polar(self, df_msd, figsize=(10, 10)):
        """
        Grafica MSD en diagrama polar (rosa de direcciones)
        
        Parameters:
        -----------
        df_msd : DataFrame
            Tabla con ángulo y MSD
        figsize : tuple
            Tamaño de la figura
        """
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='polar')
        
        # Convertir ángulos a radianes
        angles_rad = np.radians(df_msd['Ángulo (°)'].values)
        msd_values = df_msd['MSD (mm)'].values
        
        # Graficar
        bars = ax.bar(angles_rad, msd_values, width=np.radians(5), alpha=0.7, edgecolor='black')
        
        # Colorear barras por valor
        colors = plt.cm.viridis(msd_values / msd_values.max())
        for bar, color in zip(bars, colors):
            bar.set_facecolor(color)
        
        # Configuración
        ax.set_theta_zero_location('E')
        ax.set_theta_direction(1)
        ax.set_xticks(np.radians(np.arange(0, 180, 30)))
        ax.set_xticklabels([f'{i}°' for i in range(0, 180, 30)])
        ax.set_title('Mean Segment Depth (MSD) por Dirección\n', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel('MSD (mm)', labelpad=30)
        
        plt.tight_layout()
        plt.savefig('msd_polar.png', dpi=150, bbox_inches='tight')
        print("✓ Gráfico guardado: msd_polar.png")
        plt.show()
    
    def plot_surface_3d(self, figsize=(14, 6)):
        """
        Grafica la superficie 3D con los diámetros superpuestos
        
        Parameters:
        -----------
        figsize : tuple
            Tamaño de la figura
        """
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # Plotear superficie
        valid = ~np.isnan(self.Z)
        ax.scatter(self.XX[valid], self.YY[valid], self.Z[valid], 
                  c=self.Z[valid], cmap='viridis', s=3, alpha=0.6)
        
        # Superponer diámetros en algunos ángulos
        angles_plot = [0, 45, 90, 135]
        colors_diameters = ['red', 'green', 'blue', 'orange']
        
        for angle, color in zip(angles_plot, colors_diameters):
            distance, profile, valid_radial = self._extract_radial_profile(angle)
            
            angle_rad = np.radians(angle)
            x_radial = distance * np.cos(angle_rad)
            y_radial = distance * np.sin(angle_rad)
            
            ax.plot(x_radial[valid_radial], y_radial[valid_radial], profile[valid_radial], 
                   color=color, linewidth=2.5, label=f'{angle}°')
        
        ax.set_xlabel('X (mm)', fontsize=10)
        ax.set_ylabel('Y (mm)', fontsize=10)
        ax.set_zlabel('Z (mm)', fontsize=10)
        ax.set_title('Superficie 3D Gocator con Diámetros', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        
        plt.tight_layout()
        plt.savefig('surface_3d.png', dpi=150, bbox_inches='tight')
        print("✓ Gráfico guardado: surface_3d.png")
        plt.show()
    
    def save_results(self, df_msd, output_file='msd_results.xlsx'):
        """
        Guarda los resultados en Excel
        
        Parameters:
        -----------
        df_msd : DataFrame
            Tabla con MSD por ángulo
        output_file : str
            Nombre del archivo de salida
        """
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            
            # Hoja 1: MSD por ángulo
            df_msd.to_excel(writer, sheet_name='MSD_por_Ángulo', index=False)
            
            # Hoja 2: Resumen estadístico
            valid_msd = df_msd['MSD (mm)'].dropna()
            summary = pd.DataFrame({
                'Parámetro': [
                    'MSD Promedio',
                    'MSD Máximo',
                    'MSD Mínimo',
                    'Desv. Estándar',
                    'Rango (Max-Min)',
                    'Baseline',
                    'Diámetro muestra (mm)',
                    'Puntos válidos',
                    'Puntos totales'
                ],
                'Valor': [
                    valid_msd.mean(),
                    valid_msd.max(),
                    valid_msd.min(),
                    valid_msd.std(),
                    valid_msd.max() - valid_msd.min(),
                    self.baseline,
                    self.diameter_mm,
                    np.sum(~np.isnan(self.Z)),
                    self.Z.size
                ]
            })
            summary.to_excel(writer, sheet_name='Resumen', index=False)
            
            # Hoja 3: Configuración
            config = pd.DataFrame({
                'Parámetro': [
                    'Paso X (mm)',
                    'Paso Y (mm)',
                    'X mínimo (mm)',
                    'X máximo (mm)',
                    'Y mínimo (mm)',
                    'Y máximo (mm)',
                    'Muestras X',
                    'Muestras Y'
                ],
                'Valor': [
                    self.x_step,
                    self.y_step,
                    self.X[0],
                    self.X[-1],
                    self.Y[0],
                    self.Y[-1],
                    len(self.X),
                    len(self.Y)
                ]
            })
            config.to_excel(writer, sheet_name='Configuración', index=False)
        
        print(f"\n✓ Resultados guardados: {output_file}")


# ============================================================================
# EJEMPLO DE USO
# ============================================================================
if __name__ == "__main__":
    
    print("="*60)
    print("CALCULADORA DE MSD RADIAL - DATOS GOCATOR")
    print("="*60)
    
    # 1. Cargar datos
    calc = RadialMSDCalculator('Daya_Thayra.xlsx', diameter_mm=100)
    
    # 2. Establecer baseline (Z máximo)
    calc.set_baseline(method='max')
    
    # 3. Calcular MSD para múltiples ángulos (cada 5 grados)
    print("\n" + "="*60)
    msd_results = calc.calculate_msd_all_angles(angle_step=5)
    
    # 4. Visualizar perfiles radiales en 4 direcciones
    print("\n" + "="*60)
    print("📊 Generando visualizaciones...")
    calc.plot_radial_profiles(angles=[0, 45, 90, 135])
    
    # 5. Graficar MSD en diagrama polar
    calc.plot_msd_polar(msd_results)
    
    # 6. Superficie 3D con diámetros
    calc.plot_surface_3d()
    
    # 7. Guardar resultados en Excel
    print("\n" + "="*60)
    calc.save_results(msd_results, output_file='msd_results.xlsx')
    
    print("\n" + "="*60)
    print("✅ ¡ANÁLISIS COMPLETADO!")
    print("="*60)
    print("\nArchivos generados:")
    print("  • msd_results.xlsx (Tabla de resultados)")
    print("  • radial_profiles.png (Perfiles en 4 direcciones)")
    print("  • msd_polar.png (Diagrama polar)")
    print("  • surface_3d.png (Superficie 3D)")
