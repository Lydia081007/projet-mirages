"""
Module: SimRayon
"""
import numpy as np
from scipy.integrate import solve_ivp
from fichier_constantes import *
from matplotlib import pyplot as plt
from RechercheRacine import bissection
import time 

"""
Q2
"""
#partie de la 2.2 mais on en a besoin dans notre ode
def profilTemperatureLin(z, Th_ = Th, Tsol_ = Tsol):                  
   
    if z < 0:
        T = Tsol_   #choix standard pour quand sous le sol
        dTdz = 0
        return T, dTdz
   
    if z < h:
        pente = (Th_ - Tsol_) / h
        T = pente * z + Tsol_
        dTdz = pente
        return T, dTdz
   
    return Th_, 0.0


#2.1
def odefunction(x, y, profilTemperature, Th_, Tsol_):
   
    z = y[0]
    i = y[1]
   
    T, dTdz = profilTemperature(z, Th_, Tsol_)
               
    n = 1 + (ns - 1)*(p / ps) * (Ts / T)
    dndz = (ns - 1)* (p / ps) * Ts * (-dTdz) / (T**2)
   
    dy = np.zeros(2)
    dy[0] = np.tan(i)
    dy[1] = (1.0 / n) * dndz
   
    return dy


#2.2
def trajetRayonEuler(x_span, y0, dx, profilTemperature, Th_, Tsol_):  
    x0, xf = x_span
   
    pas = int((xf - x0) / dx) + 1 #prendre xf
   
    x = np.linspace(x0, xf, pas) # tableau de pas point distancés de dx        
    Y = np.zeros((2, pas))
   
    Y[:, 0] = y0
   
    for k in range(pas - 1):      
        dy = odefunction(x[k], Y[:, k], profilTemperature, Th_ = Th, Tsol_ = Tsol)#les deux lignes a l'indice k (Y)
        Y[:, k+1] = Y[:, k] + dx * dy # nouveau y = ancien y + distance * pente
    return x, Y


#2.3
def trajetRayonIVP(x_span, y0, rtol, profilTemperature, Th_ = Th, Tsol_ = Tsol):
    def f(x, y):
        return odefunction(x, y, profilTemperature, Th_, Tsol_)
   
    sol = solve_ivp(
        fun=f,    
        t_span=x_span,
        y0=y0,
        rtol=rtol,
        atol=rtol
    )
    x = sol.t
    y = sol.y
    return x, y


#2.4
#on choisit un rtol de 10^-10 pour avoir un pas d'intégration très très très petit et ainsi une bonne approximation car petite erreur

i0 = -1 * (np.pi/180)
y0 = np.array([z0,i0])

x_ivp, y_ivp = trajetRayonIVP([x0, xf], y0, rtol=1e-10, profilTemperature = profilTemperatureLin)
dx_val = [10, 5, 2, 1, 0.5, 0.1, 0.05, 0.001]
errors = [] #créer un tableau où on va stocker les erreurs
times = []
for dx in dx_val:
    t0 = time.time()
    x_euler, y_euler = trajetRayonEuler([x0, xf], y0, dx, profilTemperatureLin,Th_= Th, Tsol_= Tsol)
    t1 = time.time()
    
    times.append(t1 - t0)
    
    Z_interp = np.interp(x_euler, x_ivp, y_ivp[0, :])

    err = np.max(np.abs(y_euler[0, :] - Z_interp))
    errors.append(err)


fig, ax1 = plt.subplots()

ax1.set_xscale("log")
ax1.set_yscale("log")

ax1.plot(dx_val, errors, marker='o', color='b', label="Erreur max sur z")
ax1.set_xlabel("dx (m)")
ax1.set_ylabel("Erreur max sur z (m)", color='b')
ax1.tick_params(axis='y', labelcolor='b') #changer couleur des valeurs graduées sur l'axe

ax2 = ax1.twinx()
ax2.set_yscale("log")

ax2.plot(dx_val, times, marker='s', color='r', label="Temps de calcul")
ax2.set_ylabel("Temps de calcul (s)", color='r')
ax2.tick_params(axis='y', labelcolor='r')

plt.title("Erreur et temps de calcul en fonction du pas dx (échelles log)")
plt.grid(True, which="both", linestyle='--', alpha=0.5)

# Ajouter la légende combinée :
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
plt.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best")
plt.show()


#pour nous, dx = 0.1 est un bon pas car l'erreur suffisamment faible et le temps de calcul est acceptable



#2.5
imin, imax = -1, 0.1  # degrés
angles_deg = np.linspace(imin, imax, 75)
angles_rad = np.deg2rad(angles_deg)

dx = 0.1  # pas choisi pour Euler, basé sur étude de convergence

plt.figure(figsize=(10,6))

for i0 in angles_rad:
    y0 = np.array([z0, i0])
    x, Y = trajetRayonEuler([x0, xf], y0, dx, profilTemperatureLin, Th_ = Th, Tsol_ = Tsol)
   
   
    # Détecter le moment où le rayon touche le sol
    idx_sol = np.where(Y[0, :] <= 0)[0]#pour un angle, on a sa position tous les 0.1 mètres donc quand ca passe en dessous du sol pour un meme angle, ca s'arrete
    if len(idx_sol) > 0: # si idx contient au moins un indice (touche le sol)
        x_plot = x[:idx_sol[0]+1]
        z_plot = Y[0, :idx_sol[0]+1] #pour descendre l'endroit où il vient couper le tableau dans la première colonne (on plot jusque idx sol et +1 on prend le contact avec le sol)-> aussi l'endroit où il s'arrête de parcourir le tableau(le couper àpdu moment où on voit des valeurs négatives dans la hauteur d'où part notre rayon) (si on l'avait pas mis il couperait une valeur trop haut)
    else :
        x_plot = x
        z_plot = Y[0, :]
   
    plt.plot(x_plot, z_plot, color = 'b')
    # Afficher les croix
    if  np.any((Y[0, :] <= 0)):
        plt.plot(x[np.argmax(Y[0, :] <=0)], 0, 'rx', markersize = 4)

plt.xlabel("Distance depuis la source x (m)")
plt.ylabel("Hauteur z (m)")
plt.axhline(0, linestyle = '--')
plt.title("Trajets des rayons lumineux")
plt.legend()
plt.grid(True)
plt.show()

"""
Q3
"""
#3.1
def g_angle(i0):
    y0 = np.array([z0, i0])
    x, Y = trajetRayonEuler([x0, xf], y0, dx, profilTemperatureLin, Th_ = Th, Tsol_ = Tsol)

    # Si le rayon touche le sol → interpolation du point d'impact
    idx = np.where(Y[0, :] <= 0)[0]
    if len(idx) > 0:
        return np.nan
   
    z_xf = np.interp(xf, x, Y[0, :]) #xf = endroit ou on veut avoir la valeur de la fonction
     
    return z_xf - zf

#parcourir différents angles
angles = np.linspace(np.deg2rad(-2),np.deg2rad(0.5), 300)

images = [] #image de la fonction g angle d'ecart

for a in angles:
    images.append(g_angle(a)) #pour un angle a, il calcule l'ecart en z(xf) et zf et le met dans images_iO
   
plt.figure()
plt.plot(np.rad2deg(angles), images,'b')
plt.xlabel('Angles initiaux i0 (rad)')
plt.ylabel('Écart entre z(xf) et zf')
plt.title ('Recherche écart entre z(xf) et zf ')
plt.axhline(0, linestyle = '--', color ='r')
plt.grid()
plt.axhline(0, linestyle='--', color='r', label='z(xf)=zf')
plt.legend()
plt.show()

#Recherche des racines de ecart_zf_zi

sol1, _ = bissection(g_angle, np.deg2rad(-0.3), np.deg2rad(0.0), tol=1e-5) #bissection renvoit statut et la racine, on veut que le premier element l
sol2, _ = bissection(g_angle, np.deg2rad(0.0), np.deg2rad(0.3), tol=1e-5)
print(sol1,sol2)
solutions = ([sol1,sol2])
 
plt.figure()
x, Y = trajetRayonEuler([0, xf], [1,sol1], dx, profilTemperatureLin, Th_ = Th, Tsol_ = Tsol)
plt.plot(x,Y[0,:],'-g')
x, Y = trajetRayonEuler([0, xf], [1,sol2], dx, profilTemperatureLin, Th_ = Th, Tsol_ = Tsol)
plt.plot(x,Y[0,:],'-r')
plt.axhline(0, color='k', linestyle='--', label="Sol")
plt.grid(True)
plt.plot(1000,1.5,'o')
# comment trouver les bornes ? je trace le graphique de ma fonction d'ecart pour trouver les racines et en fonction de mon graphique, je trouve les deux intervalles ou chercher mes deux angles


   
#3.2
angles_obs = []

for i0 in solutions:
   
    # intégration du rayon
    x, Y = trajetRayonEuler([x0, xf], [z0, i0], dx, profilTemperatureLin, Th_ = Th, Tsol_ = Tsol)
   
    # récupération des angles i(x)
    i_vals = Y[1, :]
   
    # angle final
    i_final = i_vals[-1]
   
    angles_obs.append(i_final)


# -----------------------------
# 2. DISTANCE ANGULAIRE MAXIMALE
# -----------------------------
if len(angles_obs) >= 2:
   
    theta1 = angles_obs[0]
    theta2 = angles_obs[1]
   
    delta_theta = abs(theta2 - theta1)  # radians
    delta_theta_deg = np.rad2deg(delta_theta)
    print("Angles d’arrivée :", theta1, theta2) 
    print("Distance angulaire maximale (deg) :", delta_theta_deg)
    
    

else:
    print("Pas assez d'images pour calculer une distance angulaire.")


# -----------------------------
# 3. PROJECTION SUR PLAN VERTICAL
# -----------------------------
L = 1  # distance écran (1 m)

plt.figure()

# écran vertical
plt.axvline(x=L, color='b', linestyle="--", label="Ecran")

# projection des images
for k, i_f in enumerate(angles_obs):
   
    y_proj = L * np.tan(i_f)
    
    if k == 0:
        plt.plot(L, y_proj, 'ro', label="Images projetées")
    else:
        plt.plot(L, y_proj, 'ro')

# ligne horizontale = niveau de l'œil
plt.axhline(0, color='r', linewidth=0.5, label="Niveau de l'œil")

plt.xlabel("Distance (m)")
plt.ylabel("Hauteur projetée (m)")
plt.title("Projection angulaire des images sur un plan vertical")

plt.grid()
plt.legend()
plt.show()
    
    
"""
Q4
"""
def profilTemperatureLin_4(z,Th_4, Tsol_4):
   
    if z < 0:
        T = Tsol_4   #choix standard pour quand sous le sol
        dTdz = 0
        return T, dTdz
   
    if z < h:
        pente = (Th_4 - Tsol_4) / h
        T = pente * z + Tsol_4
        dTdz = pente
        return T, dTdz
   
    return Th_4, 0.0

def para_image(img): #paramètres de l'image
    hauteur_px, largeur_px = img.shape[0], img.shape[1]
   
    #Hauteur d'un pixel
    hauteur_un_pixel = h_voiture / hauteur_px
    return hauteur_px, largeur_px, hauteur_un_pixel

def tab_hauteur_pixels(Nombres_pixels, Hauteur_voiture = h_voiture):
    tab = np.linspace(Hauteur_voiture, -2*Hauteur_voiture, 3*Nombres_pixels)
    print('Tableau des hauteurs de chaque pixels',tab)
    return tab

def angle_observateur(ligne_de_pixelnontraite, tab):
    z = tab[ligne_de_pixelnontraite]
    angle = np.arctan((z - zf)/ xf)
    return angle

def hauteur_pixel_image_origine_qui_emet(angle, Hauteur_observateur = zf, Th = Th_4,  Tsol = Tsol_4):
    y0 = [Hauteur_observateur,np.pi-angle]
    x, Y = trajetRayonEuler([xf, x0], y0, -dx, profilTemperatureLin_4, Th_ = Th, Tsol_ = Tsol)
    z0 = Y[0,-1]
    return z0

def numero_ligne_pixel(z0, H):
    if z0>h_voiture:
        return None
    else:
        numero_pixel = round((h_voiture - z0) * (H / h_voiture)) #H / h_voiture = hauteur d'un pixel
    return numero_pixel

def recopier_ligne_de_pixels(img_out, px_origine,px_dest):
    img_out[px_dest,:,:]= img[px_origine,:,:]

def image(img, Hauteur_observateur = zf):
    #Paramètres de l'image
    H,L,hauteur_un_pixel = para_image(img)
   
    #Nouvelle image
    img_out = np.ones((4*H,L,3), dtype = img.dtype)*255 #(2-(-6)) / hauteur de la voiture
    plt.imshow(img_out)
    plt.show()
   
    tab = tab_hauteur_pixels(H, h_voiture) #H = hauteur de l'image (400 pixels) -> calculer la hauteur de chaque pixel
   
   
    # Calcul pour les pixels qui sont au dessus de la ligne de variation de temperature
    for k in range(len(tab)):
        if tab[k]>h: #endroit ou la temperature ne varie plus (ligne variation temperature)
            img_out[k,:,:]= img[k,:,:]
        else:
            ligne_de_pixelnontraite = k
            break
    print(ligne_de_pixelnontraite, tab[ligne_de_pixelnontraite],len(tab))  
    plt.imshow(img_out)
    plt.show()
    #Calcul pour les pixels qui sont en dessous de la ligne de variation de temperature
       
    #Boucle
    #On demarre de ligne de pixel non traité et on va jusqu'a 2*H
   
    for l in range(ligne_de_pixelnontraite, 2*H):
        angle = angle_observateur(l, tab)
        z0 = hauteur_pixel_image_origine_qui_emet(angle)
        numero_pixel = numero_ligne_pixel(z0, H)
        if numero_pixel is not None:
            recopier_ligne_de_pixels(img_out, numero_pixel, l)
    # Afficher l'image finale (img_out)
    #plt.imshow(img_out)
    #plt.show()
       
   
##########################################################################
# Execution

img = plt.imread("image_voiture.jpg")
plt.imshow(img)
plt.show()  

image(img)

"""
Q bonus
"""

    
    

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    








