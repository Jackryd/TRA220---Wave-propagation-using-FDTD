%%%%%%%%%%%%%%%%%%%%%%%%     3D FDTD PML      %%%%%%%%%%%%%%%%%%%%%%%%%%%%
% BASED ON PAPER :                                                       %
% Book "Acoustics in Moving Inhomogeneous Media"                         %
%                                                                        %
%                       TEST WITH Semi reflecting bc                            %
%                                                                        %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

tic
clear all
close all;
       % ABC   % sand
x_in_m= 40;%120;        % m
y_in_m= 40;%120;       % m
z_in_m= 40;%80;       % m

c0 = 1500;        % speed of sound in water m/s
f=300;            % max limit frequency of interest
lambda= c0/f;
sim_time= 50*1e-3;     % simulation time in second (aprox  0.005 + t0*dt)

sampling=15;         % accuracy, sampling per wavelength

dx=lambda/sampling;

dr=1/sqrt(3)*dx;%(dx^-2+dx^-2+dx^-2)^(-1/2);
dt=0.95*dr/c0;   %sand sqrt(2/3)*
Cr=(c0*dt)/dr;       % set Courant condition
fprintf('Courant condition= %d .\n',Cr);
step=dt/dx;                   %  
fs=1/dt;
t0 =ceil((1*3e-3)/dt); %50;       %dealey in m sec => 3.5  
%width =ceil((3*1e-3)/dt);

Nx=length(0:dx:x_in_m);
Ny=length(0:dx:y_in_m);
Nz=length(0:dx:z_in_m);
xDim = Nx;       %nodes in x direction
yDim = Ny;       % nodes in x direction
zDim = Nz;       % nodes in x direction

rho0 = 1000;     %densitykg/m^3
rho=zeros(xDim,yDim,zDim);
rho(:,:,:)=rho0;  %densitykg/m^3

% water
K = rho.*c0.^2;    %adiabatic bulk modulus,
b=1/rho;

%% semi-reflective boundary
%p_atm=1013.25*1e2; %atmospheric pressure in Pa
%p_h=zeros(xDim,yDim,zDim);
% for n=1:Nz
% p_h(:,:,n)=p_atm+rho0(:,:,n).*9.81.*(n*dx); %ambient pressure/ hydrostatic pressure
% 
% end

% P_s=p_atm+1000*9.81.*10; %pressure at 10 m in Pa 


%%
% % soft soil from book pg.371
% gamma= ;%tortuosity ( alpha in book!)
% omega ;% porosity
% b_bed=omega/(gamma*rho0); %sea bed
% P_0=; %ambient pressure
% K_0=P_0/omega; 


% % q=1.6;
% % %alpha_sand=2*q^2 ;%tortuosity ( alpha in book!)
% % %tau=15e-4; % typical ground surface
% % sigma=5e4; % flow resistivity
% % omega=0.35 ;% porosity
% % s_c=4/3*q^2/omega;
% % rho_e = s_c*1225/omega;
% % %P_s=102005;
% % K_s=rho0*c0^2/omega; 
% % b_s=1/rho_e;%(sigma*tau)
% % %K_s=100000/omega;
% % %%%b_s=omega/(alpha_s*1000)
% % %b_s=1/(sigma*tau);
% % alpha_sand=sigma/rho_e;




%%
p=zeros(xDim,yDim,zDim);
px=zeros(xDim,yDim,zDim);
py=zeros(xDim,yDim,zDim);
pz=zeros(xDim,yDim,zDim);
ux = zeros(xDim-1,yDim,zDim);
uy = zeros(xDim,yDim-1,zDim);
uz = zeros(xDim,yDim,zDim-1);

Q=zeros(xDim,yDim,zDim);
alpha_x=zeros(xDim,yDim,zDim);
alpha_y=zeros(xDim,yDim,zDim);
alpha_z=zeros(xDim,yDim,zDim);
%alpha_s=zeros(xDim,yDim,zDim);

psi_px=zeros(xDim,yDim,zDim);
psi_py=zeros(xDim,yDim,zDim);
psi_pz=zeros(xDim,yDim,zDim);
psi_vx=zeros(xDim-1,yDim,zDim);
psi_vy=zeros(xDim,yDim-1,zDim);
psi_vz=zeros(xDim,yDim,zDim-1);

%% ABC PML region
% X
%ABC
alpha_max_x=1e4;
G_x=3;
N_pml_width_x=20;

for nx=1:N_pml_width_x
    
    %x
    alpha_x(N_pml_width_x -nx+1,:,:)=alpha_max_x*(nx/N_pml_width_x )^G_x ; % attenuaton coefficient x direction
    alpha_x(xDim-N_pml_width_x +nx,:,:)=alpha_max_x*(nx/N_pml_width_x )^G_x;
end

%% Y
alpha_max_y=1e4;%000;%100000;%500000;    % max attenuation
G_y=3;                          % gradual growth
N_pml_width_y  = 20;%10;            % length of pml region( x and Y

for ny=1:N_pml_width_y
    
    %x
    % %     alpha_x(N_pml_width -nx+1,:,:)=alpha_max*(nx/N_pml_width )^G  ; % attenuaton coefficient x direction
    % %     alpha_x(xDim-N_pml_width +nx,:,:)=alpha_max*(nx/N_pml_width )^G;
    %y
    alpha_y(:,N_pml_width_y -ny+1,:)=alpha_max_y*(ny/N_pml_width_y )^G_y  ; % attenuaton coefficient Y direction alphaY
    alpha_y(:,yDim-N_pml_width_y +ny,:)=alpha_max_y*(ny/N_pml_width_y )^G_y;
    
end
%% Z
alpha_max_z=1e4;    % max attenuation
G=3;                     % gradual growth
N_pml_width_z  = 20;    

for nz=1:N_pml_width_z
    
   alpha_z(:,:,N_pml_width_z -nz+1)=alpha_max_z*(nz/N_pml_width_z )^G  ; % attenuaton coefficient Y direction alphaY
    alpha_z(:,:,zDim-N_pml_width_z +nz)=alpha_max_z*(nz/N_pml_width_z )^G;
    
% alpha_z(:,:,N_pml_width_z -nz+1)=alpha_sand  ; % attenuaton coefficient Y direction alphaY
%     alpha_z(:,:,zDim-N_pml_width_z +nz)=alpha_sand;
%  K(:,:,N_pml_width_z -nz+1)=K_s;
%   K(:,:,zDim-N_pml_width_z +nz)=K_s;
%  
%  b(:,:,N_pml_width_z -nz+1)=b_s;
%  b(:,:,zDim-N_pml_width_z +nz)=b_s;
%   
  
 
 
end

%% sand/ ground
c_s=1600;                            % speed of sound in sediment
rho_s=1200;                          % density of sediment 

K_s = rho_s.*c_s.^2;                 %adiabatic bulk modulus,
b_s=1/rho_s;

% impedance
Z1=rho0*c0;                           % water impedance
Z2=rho_s*c_s;                        % sediment impedance
alpha_sand=1-((Z2-Z1)/(Z2+Z1));      % absorption coeficient 

G=0;
N_pml_width_s=0;%ceil(10/dx) %20; % sand 10 m
% 
for nz=1:N_pml_width_s
alpha_s(N_pml_width_s -nz+1,:,:)=alpha_sand* (nz/N_pml_width_s )^G  ; % attenuaton coefficient Y direction alphaY
alpha_s(xDim-N_pml_width_z +nz,:,:)=alpha_sand* (nz/N_pml_width_s )^G  ; % attenuaton coefficient Y direction alphaY
K(N_pml_width_s -nz+1,:,:)=K_s;
b(N_pml_width_s -nz+1,:,:)=b_s;
K(xDim-N_pml_width_s +nz,:,:)=K_s;
b(xDim-N_pml_width_s +nz,:,:)=b_s;
end
% % 
for nz=1:N_pml_width_s
alpha_s(:,N_pml_width_s -nz+1,:)=alpha_sand* (nz/N_pml_width_s )^G  ; % attenuaton coefficient Y direction alphaY
alpha_s(:,yDim-N_pml_width_z +nz,:)=alpha_sand* (nz/N_pml_width_s )^G  ; % attenuaton coefficient Y direction alphaY
K(:,N_pml_width_s -nz+1,:)=K_s;
b(:,N_pml_width_s -nz+1,:)=b_s;
K(:,yDim-N_pml_width_s +nz,:)=K_s;
b(:,yDim-N_pml_width_s +nz,:)=b_s;
end
% % 
% % % K(:,:,zDim-10)=0;
for nz=1:N_pml_width_s
alpha_s(:,:,N_pml_width_s -nz+1)=alpha_sand* (nz/N_pml_width_s )^G  ; % attenuaton coefficient Y direction alphaY
alpha_s(:,:,zDim-N_pml_width_z +nz)=alpha_sand* (nz/N_pml_width_s )^G  ; % attenuaton coefficient Y direction alphaY
K(:,:,N_pml_width_s -nz+1)=K_s;
b(:,:,N_pml_width_s -nz+1)=b_s;
K(:,:,zDim-N_pml_width_s +nz)=K_s;
b(:,:,zDim-N_pml_width_s +nz)=b_s;
end
% % 

%% sampling points

Point_1=ceil([(xDim/2),(yDim/2),(zDim/2)]);
%Point_2=ceil([(xDim/2),Point_1(2)/2,(zDim/2)]);
Point_2=ceil([(xDim/2),yDim/2,((Point_1(3)-N_pml_width_z)/2)+N_pml_width_z]);  % Change for ground

Point_3=ceil([(xDim/2),yDim/2,N_pml_width_z/2]);
% Point_4=ceil([(xDim/2),yDim/2,(9)]);   
fprintf('Mic distance  %d .\n ',(Point_1(3)-Point_2(3))*dx);
%%
x_per=permute(alpha_x,[2,1,3]);
y_per=permute(alpha_y,[2,1,3]);
z_per=permute(alpha_z,[2,1,3]);




dpsi_pxdx = (1/dx)*(psi_px(2:end,:,:) - psi_px(1:end-1,:,:));
dpsi_pydy = (1/dx)*(psi_py(:,2:end,:) - psi_py(:,1:end-1,:));
dpsi_pzdz = (1/dx)*(psi_pz(:,:,2:end) - psi_pz(:,:,1:end-1));
% dpsi_pxdx = (1/dx)*cat(1,psi_px(1,:,:), psi_px(2:end,:,:) - psi_px(1:end-1,:,:), -psi_px(end,:,:));
% dpsi_pydy = (1/dx)*cat(2,psi_py(:,1,:), psi_py(:,2:end,:) - psi_py(:,1:end-1,:), -psi_py(:,end,:));
% dpsi_pzdz = (1/dx)*cat(3,psi_pz(:,:,1), psi_pz(:,:,2:end) - psi_pz(:,:,1:end-1), -psi_pz(:,:,end));

dpsi_vxdx = (1/dx)*cat(1,psi_vx(1,:,:), psi_vx(2:end,:,:) - psi_vx(1:end-1,:,:), -psi_vx(end,:,:));
dpsi_vydy = (1/dx)*cat(2,psi_vy(:,1,:), psi_vy(:,2:end,:) - psi_vy(:,1:end-1,:), -psi_vy(:,end,:));
dpsi_vzdz = (1/dx)*cat(3,psi_vz(:,:,1), psi_vz(:,:,2:end) - psi_vz(:,:,1:end-1), -psi_vz(:,:,end));

% dpsi_pxdx = -(1/dx)*(psi_px(1:end-1,:,:) - psi_px(2:end,:,:));
% dpsi_pydy = -(1/dx)*(psi_py(:,1:end-1,:) - psi_py(:,2:end,:));
% dpsi_pzdz = -(1/dx)*(psi_pz(:,:,1:end-1) - psi_pz(:,:,2:end));
% dpsi_pxdx = (1/dx)*cat(1,-psi_px(1,:,:), psi_px(1:end-1,:,:) - psi_px(2:end,:,:), psi_px(end,:,:));
% dpsi_pydy = (1/dx)*cat(2,-psi_py(:,1,:), psi_py(:,1:end-1,:) - psi_py(:,2:end,:), psi_py(:,end,:));
% dpsi_pzdz = (1/dx)*cat(3,-psi_pz(:,:,1), psi_pz(:,:,1:end-1) - psi_pz(:,:,2:end), psi_pz(:,:,end));

% dpsi_vxdx = -(1/dx)*cat(1,-psi_vx(1,:,:), psi_vx(1:end-1,:,:) - psi_vx(2:end,:,:), psi_vx(end,:,:));
% dpsi_vydy = -(1/dx)*cat(2,-psi_vy(:,1,:), psi_vy(:,1:end-1,:) - psi_vy(:,2:end,:), psi_vy(:,end,:));
% dpsi_vzdz = -(1/dx)*cat(3,-psi_vz(:,:,1), psi_vz(:,:,1:end-1) - psi_vz(:,:,2:end), psi_vz(:,:,end));

%%
pOld = p;

uxOld = ux;
uyOld = uy;
uzOld = uz;

psi_pxOld = psi_px;
psi_pyOld = psi_py;
psi_pzOld = psi_pz;

psi_vxOld = psi_vx;
psi_vyOld = psi_vy;
psi_vzOld = psi_vz;

dpdt = 0;


%% ==================== FDTD- Main loop =======================


sim_length=ceil((sim_time)/dt);

    %% Source signal pulse butter 8th
    
% %     fc_hz=750; %hz 
% %     
% %     fc = fc_hz/(2*fs);     % Cutoff frequency (normalised 0.5=nyquist)
% %       T=dt;% 1/fs;
% %       %T=1/fs; %set as 1?? kurwa sam juz nie wiem co tu ma byc 
% %       n=1:sim_length;
% %        sigma= sqrt(2*log(2))/(2*pi*(fc/T));
% %         p_input=1*exp(-T^2*(n-t0).^2/(2*sigma^2)); % Ask about amplitude?
% %           % pSource=filter([1 -1], [1 -0.995], pSource); % DC Blocker
% %     
% %     %p_input=10*( exp ((n-t0)/width).^2);
% %     
% %      [b_filter,a] = butter(8,fc_hz/(fs/2),'low');
% %          %pSource =10* exp(-.5 * ((n-t0)/width).^2);
% %         pSource=filter(b_filter,a, p_input);

% % % test source
n=1:sim_length;
fc_hz=600; %hz 
    width=0.75*1e-3/dt;%ceil(0.75*1e-4/dt);
    pSource =1e-2*exp(-.5 * ((n-t0)/width).^2);
    
   % pSource =-2.*((n-t0)/width).*exp(((n-t0)/width).^2); %test DC
%  [b_filter,a] = butter(8,fc_hz/((1/dt)/2),'low');
%  pSource=filtfilt(b_filter,a,pSource);


% %  fc_hz=750; %hz 
% % n=1:sim_length;
% % 
% % width=2;
% %      pSource =1* exp(-.5 * ((n-t0)/width).^2);
% % [b_filter,a] = butter(8,fc_hz/(fs/2),'low');
% % pSource=filter(b_filter,a,pSource);

%figure(111)
%plot(n*dt*1e3,pSource)

    x0=x_in_m/2;
     y0=y_in_m/2;
     z0=z_in_m/2;
     [Ys,Xs,Zs] = meshgrid( 0:dx:y_in_m, 0:dx:x_in_m, 0:dx:z_in_m); % for plotting Ez
 
 for n=1:sim_length
    
    coeff=2;
    Q=pSource(n)*exp(-coeff.*((Xs-x0).^2+(Ys-y0).^2+(Zs-z0).^2));
             
    % velocity 
    
    ux = uxOld  + dt*(b(1:end-1,:,:)+b(2:end,:,:))/2.*dpsi_pxdx ;
    uy = uyOld  + dt*(b(:,1:end-1,:)+b(:,2:end,:))/2.*dpsi_pydy ;
    uz = uzOld  + dt*(b(:,:,1:end-1)+b(:,:,2:end))/2.*dpsi_pzdz ;

    psi_vx = 1./(1 + dt*(alpha_x(1:end-1,:,:)+alpha_x(2:end,:,:))/2.).*( psi_vxOld + (ux - uxOld));
    psi_vy = 1./(1 + dt*(alpha_y(:,1:end-1,:)+alpha_y(:,2:end,:))/2.).*( psi_vyOld + (uy - uyOld));
    psi_vz = 1./(1 + dt*(alpha_z(:,:,1:end-1)+alpha_z(:,:,2:end))/2).*( psi_vzOld + (uz - uzOld));

    dpsi_vxdx = (1/dx)*cat(1,psi_vx(1,:,:), psi_vx(2:end,:,:) - psi_vx(1:end-1,:,:), -psi_vx(end,:,:));
    dpsi_vydy = (1/dx)*cat(2,psi_vy(:,1,:), psi_vy(:,2:end,:) - psi_vy(:,1:end-1,:), -psi_vy(:,end,:));
    dpsi_vzdz = (1/dx)*cat(3,psi_vz(:,:,1), psi_vz(:,:,2:end) - psi_vz(:,:,1:end-1), -psi_vz(:,:,end));

    p = pOld + dt*K.*(dpsi_vxdx + dpsi_vydy + dpsi_vzdz + Q);
    dpdt = (p - pOld)/dt;

    psi_px = 1./(1 + dt*alpha_x).*( psi_pxOld + dt*dpdt);
    psi_py = 1./(1 + dt*alpha_y).*( psi_pyOld + dt*dpdt);
    psi_pz = 1./(1 + dt*alpha_z).*( psi_pzOld + dt*dpdt);
    
    dpsi_pxdx = (1/dx)*(psi_px(2:end,:,:) - psi_px(1:end-1,:,:));
    dpsi_pydy = (1/dx)*(psi_py(:,2:end,:) - psi_py(:,1:end-1,:));
    dpsi_pzdz = (1/dx)*(psi_pz(:,:,2:end) - psi_pz(:,:,1:end-1));

    %%
    pOld = p;
    
    uxOld = ux;
    uyOld = uy;
    uzOld = uz;
    
    psi_pxOld = psi_px;
    psi_pyOld = psi_py;
    psi_pzOld = psi_pz;
    
    psi_vxOld = psi_vx;
    psi_vyOld = psi_vy;
    psi_vzOld = psi_vz;

    
    input_test(n)=pSource(n);
        
    Point_mes_1(n)=p(Point_1(1),Point_1(2),Point_1(3));
    Point_mes_2(n)=p(Point_2(1),Point_2(2),Point_2(3));

    Point_mes_3(n)=p(Point_3(1),Point_3(2),Point_3(3));
    
    % %%%%%%%%%%% ploting %%%%%%%%%%%%%
    
    
    P=permute(p,[2,1,3]);
    
    [X,Y,Z] = meshgrid( 1:xDim, 1:yDim, 1:zDim); % for plotting Ez
    xslice = (xDim)/2;
    yslice = (yDim)/2;
    zslice = (zDim)/2;
    %%plot simulation results and save 
    
    
    figure (2)
   
   %  if n==ceil(sim_length/2)
    
   % subplot(2,2,1);
        h=slice(X,Y,Z,P,xslice,yslice,zslice);
        set(h,'edgecolor','none')
        title(sprintf('FDTD Time = %.2f msec',n*dt*1e3))
        axis equal
        axis tight
        colorbar
        caxis([-100 100])
        xlabel('Nx')
        ylabel('Ny')
        zlabel('Nz')
        hold on
    view([0 90 0])
%    view([45 130 -25])
%     view(135,20)
%          plot3(Point_1(1),Point_1(2),Point_1(3),'d','LineWidth',3)
%          plot3(Point_2(1),Point_2(2),Point_2(3),'p','LineWidth',3)
%          plot3(Point_3(1),Point_3(2),Point_3(3),'p','LineWidth',3)
  drawnow
        
% %                 subplot(2,2,2);
% %         h=slice(X,Y,Z,P,xslice,yslice,zslice);
% %         set(h,'edgecolor','none')
% %         title(sprintf('FDTD Time = %.2f msec',n*dt*1e3))
% %         axis equal
% %         axis tight
% %         colorbar
% %        caxis([-2e5 2e5])
% %         xlabel('Nx')
% %         ylabel('Ny')
% %         zlabel('Nz')
% %         hold on
% %         plot3(Point_1(1),Point_1(2),Point_1(3),'d','LineWidth',3)
% %         plot3(Point_2(1),Point_2(2),Point_2(3),'p','LineWidth',3)
% %         view([0 0 90]);
% %         
% %     elseif n==sim_length
% %         subplot(2,2,3);
% %         
% %         h=slice(X,Y,Z,P,xslice,yslice,zslice);
% %         set(h,'edgecolor','none')
% %         title(sprintf('FDTD Time = %.2f msec',n*dt*1e3))
% %         axis equal
% %         axis tight
% %         colorbar
% %        caxis([-2e4 2e4])
% %         xlabel('Nx')
% %         ylabel('Ny')
% %         zlabel('Nz')
% %         hold on
% %         plot3(Point_1(1),Point_1(2),Point_1(3),'d','LineWidth',3)
% %         plot3(Point_2(1),Point_2(2),Point_2(3),'p','LineWidth',3)
% %         %view([90 0 0]);
% %        
% %         subplot(2,2,4);
% %         
% %         h=slice(X,Y,Z,P,xslice,yslice,zslice);
% %         set(h,'edgecolor','none')
% %         title(sprintf('FDTD Time = %.2f msec',n*dt*1e3))
% %         axis equal
% %         axis tight
% %         colorbar
% %         caxis([-2e4 2e4])
% %         xlabel('Nx')
% %         ylabel('Ny')
% %         zlabel('Nz')
% %         hold on
% %         plot3(Point_1(1),Point_1(2),Point_1(3),'d','LineWidth',3)
% %         plot3(Point_2(1),Point_2(2),Point_2(3),'p','LineWidth',3)
% %         view([0 0 90]);
% %        %  drawnow
% %        
% %     end
       
       
% %        %%%%   save figures and variables
% %        myfig= sprintf('sand_lambda_per_%d_pml_%d_alpha%d.fig', sampling,N_pml_width_x,alpha_max_x);
% %        savefig(myfig)
% %        saveas(gcf,sprintf('sand_lambda_per_%d_pml_%d_alpha%d.png', sampling,N_pml_width_x,alpha_max_x))
% %         
% %         
% %         fname = sprintf('TEST_ABC_lambda_per_%d_pml_width_%d_alpha%d.mat', sampling,N_pml_width_x,alpha_max_x);
% %         save(fname,'Point_mes_1','Point_mes_2','P','dx','dt','n','fs','Cr','Point_mes_3')
% %     
    
    
    
    

    
    
    
    
    
 end

 toc
 
 
 %%
% opengl software
 figure(11)
plot((1:n)*dt*1e3,Point_mes_1,'linewidth',2,'LineStyle','-')
hold on
plot((1:n)*dt*1e3,Point_mes_2,'linewidth',2,'LineStyle','--')
plot((1:n)*dt*1e3,Point_mes_3,'linewidth',2,'LineStyle',':')
legend('source','point 1')
% plot((1:n)*dt*1e3,pp)

figure(12)
plot(Point_mes_1,':')
hold on
 plot(Point_mes_2)
 hold on
plot(Point_mes_3,'--')

figure(13)
plot((1:n)*dt*1e3,20*log10(abs(Point_mes_1)/2e-5))

 [~,C_1]=max(Point_mes_1);
T_1=C_1*dt;

[~,C_2]=max(Point_mes_2);
T_2=C_2*dt;


time_travel=abs(T_1-T_2);
c_check=(Point_2(2)*dx)/time_travel;
fprintf('sim cound speed %d .\n ',c_check);
 
